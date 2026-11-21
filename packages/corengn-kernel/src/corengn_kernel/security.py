"""Local daemon HTTP security middleware, CSRF JSON guard, and DNS-aware SSRF validation.

Zero domain imports: reusable across FastAPI daemons and web parsers.
"""

from __future__ import annotations

import hmac
import ipaddress
import os
import socket
from collections.abc import Sequence
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

ALLOWED_LOOPBACK_HOSTS: tuple[str, ...] = (
    "127.0.0.1",
    "localhost",
    "::1",
    "testserver",
)

DEFAULT_LOOPBACK_CORS_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1:8765",
    "http://localhost:8765",
    "http://127.0.0.1:8766",
    "http://localhost:8766",
    "http://127.0.0.1:8775",
    "http://localhost:8775",
)

_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata",
        "instance-data",
    }
)

_BLOCKED_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("ff00::/8"),
)


class SSRFError(ValueError):
    """Raised when a URL fails SSRF validation (non-HTTP scheme or private/loopback IP)."""


def _extract_bearer_token(auth_header: str | None, query_token: str | None = None) -> str:
    if auth_header:
        parts = auth_header.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    if query_token:
        return query_token.strip()
    return ""


def configure_local_daemon_security(
    app: FastAPI,
    *,
    allowed_hosts: Sequence[str] | None = None,
    cors_origins: Sequence[str] | None = None,
    bearer_token_env: str | None = None,
    bearer_token: str | None = None,
    exempt_paths: Sequence[str] = ("/health", "/api/health"),
    json_csrf_paths: Sequence[str] | None = None,
) -> None:
    """Attach TrustedHostMiddleware, loopback CORSMiddleware, and optional Bearer auth."""
    hosts = list(allowed_hosts) if allowed_hosts is not None else list(ALLOWED_LOOPBACK_HOSTS)
    origins = (
        list(cors_origins)
        if cors_origins is not None
        else list(DEFAULT_LOOPBACK_CORS_ORIGINS)
    )
    if "*" in origins:
        raise ValueError("Wildcard '*' CORS origin is forbidden on local daemons.")

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=hosts,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept", "Last-Event-ID"],
    )

    exempt_set = frozenset(exempt_paths)
    csrf_paths_set = frozenset(json_csrf_paths or ())
    csrf_prefixes = tuple(p.rstrip("/") + "/" for p in csrf_paths_set if "{" not in p)

    @app.middleware("http")
    async def _daemon_security_middleware(request: Request, call_next):
        if request.method == "OPTIONS":
            return await call_next(request)

        path = request.url.path

        # 1. Optional constant-time Bearer token check
        expected_token = (bearer_token or "").strip()
        if not expected_token and bearer_token_env:
            expected_token = os.environ.get(bearer_token_env, "").strip()

        if expected_token and path not in exempt_set:
            provided = _extract_bearer_token(
                request.headers.get("authorization"),
                request.query_params.get("token"),
            )
            if not provided or not hmac.compare_digest(
                provided.encode("utf-8", errors="replace"),
                expected_token.encode("utf-8", errors="replace"),
            ):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized: valid Bearer token required."},
                    headers={"WWW-Authenticate": "Bearer"},
                )

        # 2. Optional JSON Content-Type CSRF guard on configured endpoints
        if request.method in ("POST", "PUT", "PATCH") and csrf_paths_set:
            matched = path in csrf_paths_set or any(
                path.startswith(pref) for pref in csrf_prefixes
            )
            if matched and not _has_json_content_type(request):
                return JSONResponse(
                    status_code=415,
                    content={
                        "detail": (
                            "Unsupported Media Type: Content-Type must be application/json."
                        )
                    },
                )

        return await call_next(request)


def _has_json_content_type(request: Request) -> bool:
    raw_ct = (request.headers.get("content-type") or "").strip()
    if not raw_ct:
        return False
    media_type = raw_ct.split(";", 1)[0].strip().lower()
    return media_type == "application/json" or media_type.endswith("+json")


def require_json_content_type(request: Request) -> None:
    """FastAPI dependency / guard rejecting non-JSON POST/PUT/DELETE requests with HTTP 415."""
    if not _has_json_content_type(request):
        raise HTTPException(
            status_code=415,
            detail="Unsupported Media Type: Content-Type must be application/json.",
        )


def is_blocked_ip(ip_text: str) -> bool:
    """Return True if ``ip_text`` is private, loopback, link-local, multicast, or reserved."""
    cleaned = ip_text.strip()
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return True

    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        if is_blocked_ip(str(addr.ipv4_mapped)):
            return True

    if (
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        return True

    return any(addr in net for net in _BLOCKED_NETWORKS)


def validate_public_http_url(url: str, *, resolve_dns: bool = True) -> str:
    """Validate that ``url`` uses http/https and does not target private/loopback/metadata IPs.

    Raises
    ------
    SSRFError
        If the scheme is not ``http``/``https``, the hostname is local/missing, or any
        resolved IP address falls within a private, loopback, link-local (169.254.0.0/16),
        multicast, or reserved network.
    """
    if not isinstance(url, str) or not url.strip():
        raise SSRFError("URL must be a non-empty string.")

    cleaned = url.strip()
    parsed = urlsplit(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise SSRFError(f"Blocked URL scheme {scheme!r}: only 'http' and 'https' are allowed.")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise SSRFError("URL is missing a valid hostname.")

    if (
        hostname in _BLOCKED_HOSTNAMES
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise SSRFError(f"Blocked internal/loopback hostname: {hostname!r}")

    # Check if hostname is an IP literal (including bracket-stripped IPv6 or integer/hex IPv4)
    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if is_blocked_ip(str(ip_obj)):
            raise SSRFError(f"Blocked private/loopback/reserved IP address: {hostname}")
        return cleaned

    if resolve_dns:
        port = parsed.port or (443 if scheme == "https" else 80)
        try:
            addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise SSRFError(f"DNS resolution failed for hostname {hostname!r}: {exc}") from exc

        if not addr_infos:
            raise SSRFError(f"No DNS records resolved for hostname {hostname!r}")

        for family, _socktype, _proto, _canonname, sockaddr in addr_infos:
            if family in (socket.AF_INET, socket.AF_INET6) and sockaddr:
                resolved_ip = str(sockaddr[0])
                if is_blocked_ip(resolved_ip):
                    raise SSRFError(
                        f"Blocked URL {cleaned!r}: hostname {hostname!r} resolved to "
                        f"non-public IP {resolved_ip}"
                    )

    return cleaned
