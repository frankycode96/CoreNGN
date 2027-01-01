"""Bounded stdio MCP transport for a local CoreNGN daemon."""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import re
import socket
import stat
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Timer
from typing import Any, BinaryIO
from urllib.parse import urlencode

if __package__:
    from .mcp_tools import TOOL_SPECS
else:
    from mcp_tools import TOOL_SPECS

PROTOCOL_VERSION = "2025-06-18"
MAX_FRAME_BYTES = 64 * 1024
MAX_HTTP_BYTES = 256 * 1024
MAX_TOKEN_BYTES = 4096
HTTP_TIMEOUT = 5.0


class TransportError(RuntimeError):
    """Local transport error with a diagnostic safe to expose to the client."""


def _loopback_address(url: str) -> tuple[str, int]:
    match = re.fullmatch(r"http://(\[[0-9A-Fa-f:.]+\]|[0-9.]+)(?::([0-9]{1,5}))?/?", url)
    if match is None:
        raise ValueError("CORENGN_URL must be an HTTP origin with a literal loopback IP")
    host, port_text = match.groups()
    address = ipaddress.ip_address(host.strip("[]"))
    port = int(port_text) if port_text else 80
    if (not address.is_loopback or not 0 < port <= 65535 or host.startswith("[") != (address.version == 6)
            or getattr(address, "ipv4_mapped", None)):
        raise ValueError("CORENGN_URL must be an HTTP origin with a literal loopback IP and valid port")
    return str(address), port


def _read_token(path: str) -> str:
    if path.startswith(("//", "\\\\")) or not stat.S_ISREG(Path(path).lstat().st_mode):
        raise ValueError("CORENGN_TOKEN_FILE must be a local regular file")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("CORENGN_TOKEN_FILE must be a local regular file")
        data = stream.read(MAX_TOKEN_BYTES + 1)
    if len(data) > MAX_TOKEN_BYTES or not re.fullmatch(rb"[A-Za-z0-9._~+/-]+=*", data.strip()):
        raise ValueError("CORENGN_TOKEN_FILE must contain a bounded bearer token")
    return data.strip().decode("ascii")


def _nonfinite(_: str) -> None:
    raise ValueError("Non-finite JSON number")


def _load(data: bytes) -> Any:
    return json.loads(data.decode("utf-8"), parse_constant=_nonfinite)


def _dump(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _shutdown(sock: socket.socket) -> None:
    with suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


class LocalTransport:
    """Direct HTTP client for fixed adapter handlers, never a user-exposed proxy."""

    def __init__(self, url: str, *, token_file: str = "", timeout: float = HTTP_TIMEOUT):
        self.host, self.port = _loopback_address(url)
        self._token = _read_token(token_file) if token_file else None
        if not 0 < timeout <= HTTP_TIMEOUT:
            raise ValueError("Invalid transport timeout")
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> LocalTransport:
        return cls(os.environ.get("CORENGN_URL", "http://127.0.0.1:8766"),
                   token_file=os.environ.get("CORENGN_TOKEN_FILE", ""))

    def request(
        self, method: str, path: str, *, query: Mapping[str, str] | None = None, payload: Any = None
    ) -> tuple[int, Any]:
        """Return status and JSON for a fixed origin-relative endpoint; no redirects or retries."""
        if method not in {"GET", "POST"} or not re.fullmatch(r"/[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", path):
            raise TransportError("Invalid local daemon request")
        target = f"{path}?{urlencode(query)}" if query else path
        body = _dump(payload) if payload is not None else None
        if len(target) + len(body or b"") > MAX_FRAME_BYTES:
            raise TransportError("Local daemon request exceeds the byte limit")
        headers = {"Accept": "application/json", "Connection": "close"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        if body is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        deadline = time.monotonic() + self.timeout
        timer = None
        try:
            connection.connect()
            remaining = deadline - time.monotonic()
            if remaining <= 0 or connection.sock is None:
                raise TransportError("Local daemon request timed out")
            # On Windows, shutting the socket down doesn't wake a read that is already waiting.
            connection.sock.settimeout(remaining)
            timer = Timer(remaining, _shutdown, (connection.sock,))
            timer.daemon = True
            timer.start()
            connection.request(method, target, body=body, headers=headers)
            with connection.getresponse() as response:
                if 300 <= response.status < 400:
                    raise TransportError("Local daemon returned a redirect")
                raw = response.read(MAX_HTTP_BYTES + 1)
                if time.monotonic() >= deadline:
                    raise TransportError("Local daemon request timed out")
                if len(raw) > MAX_HTTP_BYTES:
                    raise TransportError("Local daemon response exceeds the byte limit")
                return response.status, _load(raw)
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            raise TransportError("Local daemon request failed") from None
        finally:
            if timer is not None:
                timer.cancel()
            connection.close()


@dataclass(frozen=True)
class Tool:
    description: str
    input_schema: dict[str, Any]
    call: Callable[[LocalTransport, dict[str, Any]], dict[str, Any]]


def _error(request_id: str | int | None, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


class McpSession:
    """Track initialization and route tools exclusively through a fixed registry."""

    def __init__(self, transport: LocalTransport, tools: Mapping[str, Tool]):
        self.transport = transport
        self.tools = dict(tools)
        self._negotiated = False
        self._ready = False

    def handle(self, request: Any) -> dict[str, Any] | None:
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            return _error(None, -32600, "Invalid request")
        method = request.get("method")
        request_id = request.get("id")
        params = request.get("params", {})
        if "id" not in request:
            if method == "notifications/initialized" and self._negotiated and isinstance(params, dict):
                self._ready = True
            return None
        if type(request_id) not in (int, str) or not isinstance(method, str):
            return _error(None, -32600, "Invalid request")
        if isinstance(request_id, str) and (len(request_id) > 256 or re.search(r"[\ud800-\udfff]", request_id)):
            return _error(None, -32600, "Invalid request ID")
        if not isinstance(params, dict):
            return _error(request_id, -32602, "Invalid parameters")
        if method == "ping":
            result: dict[str, Any] = {}
        elif method == "initialize":
            if self._negotiated:
                return _error(request_id, -32600, "Already initialized")
            if not isinstance(params.get("protocolVersion"), str) or not all(
                isinstance(params.get(name), dict) for name in ("capabilities", "clientInfo")
            ):
                return _error(request_id, -32602, "Invalid initialization parameters")
            self._negotiated = True
            result = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}},
                      "serverInfo": {"name": "corengn-mcp", "version": "0.1.0"}}
        elif not self._ready:
            return _error(request_id, -32000, "Server is not initialized")
        elif method == "tools/list":
            result = {"tools": [{"name": name, "description": tool.description, "inputSchema": tool.input_schema}
                                for name, tool in self.tools.items()]}
        elif method == "tools/call":
            name, args = params.get("name"), params.get("arguments", {})
            if not isinstance(name, str) or name not in self.tools or not isinstance(args, dict):
                return _error(request_id, -32602, "Unknown tool or invalid arguments")
            try:
                result = self.tools[name].call(self.transport, args)
            except Exception:
                # Never echo HTTP response bodies or arbitrary handler exception details.
                result = {"isError": True, "content": [{"type": "text", "text": "CoreNGN tool call failed"}]}
        else:
            return _error(request_id, -32601, "Method not found")
        return {"jsonrpc": "2.0", "id": request_id, "result": result}


def serve(source: BinaryIO, sink: BinaryIO, session: McpSession) -> None:
    """Read and write complete UTF-8 frames, stopping on an unbounded line."""
    while frame := source.readline(MAX_FRAME_BYTES + 1):
        if len(frame) > MAX_FRAME_BYTES or not frame.endswith(b"\n"):
            sink.write(_dump(_error(None, -32700, "Oversized or incomplete frame")) + b"\n")
            sink.flush()
            return
        try:
            reply = session.handle(_load(frame))
        except (ValueError, RecursionError):
            reply = _error(None, -32700, "Parse error")
        if reply is None:
            continue
        try:
            encoded = _dump(reply)
        except (ValueError, TypeError, RecursionError):
            encoded = _dump(_error(reply["id"], -32603, "Response encoding failed"))
        if len(encoded) + 1 > MAX_FRAME_BYTES:
            encoded = _dump(_error(reply["id"], -32000, "Response exceeds the byte limit"))
        sink.write(encoded + b"\n")
        sink.flush()


def main() -> int:
    try:
        session = McpSession(LocalTransport.from_env(), {name: Tool(*spec) for name, spec in TOOL_SPECS.items()})
    except (ValueError, OSError):
        print("Invalid CoreNGN MCP URL or token-file configuration.", file=sys.stderr)
        return 2
    try:
        serve(sys.stdin.buffer, sys.stdout.buffer, session)
    except BrokenPipeError:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
