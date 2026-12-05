"""Dual-protocol local LLM client (Ollama `/api/chat` + OpenAI `/v1/chat/completions`).

Includes a TTL-cached reachability probe so repeated daemon health checks execute
in under 5 ms without blocking on socket timeouts.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from typing import Any

import httpx

_PROBE_CACHE_LOCK = threading.Lock()
# Cache key: (normalized_base_url, id(httpx.get)) -> (reachable_bool, monotonic_timestamp)
_PROBE_CACHE: dict[tuple[str, int], tuple[bool, float]] = {}


def clear_llm_probe_cache() -> None:
    """Clear the TTL reachability cache (useful in deterministic tests)."""
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE.clear()


def _normalize_base_url(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return base


def probe_llm_reachable(
    llm_base_url: str,
    timeout: float = 1.5,
    *,
    ttl_seconds: float = 5.0,
    force: bool = False,
) -> bool:
    """Probe whether an Ollama (`/api/tags`) or OpenAI (`/v1/models`) server responds HTTP 200.

    Results are cached for ``ttl_seconds`` (default 5.0s) keyed by ``(base_url, id(httpx.get))``
    so `/api/health` calls return in ``<0.1 ms`` while monkeypatching ``httpx.get`` in tests
    transparently invalidates the cached entry.
    """
    base = _normalize_base_url(llm_base_url)
    cache_key = (base, id(httpx.get))
    now = time.monotonic()

    if not force and ttl_seconds > 0.0:
        with _PROBE_CACHE_LOCK:
            cached = _PROBE_CACHE.get(cache_key)
            if cached is not None and (now - cached[1]) < ttl_seconds:
                return cached[0]

    reachable = False
    for path in ("/api/tags", "/v1/models"):
        try:
            resp = httpx.get(f"{base}{path}", timeout=timeout)
            if resp.status_code == 200:
                reachable = True
                break
        except httpx.HTTPError:
            continue

    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE[cache_key] = (reachable, time.monotonic())
    return reachable


class LocalLLMClient:
    """Ollama & OpenAI-compatible local inference client with streaming & TTL health probe."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5-coder:7b",
        *,
        api_key: str = "local",
        timeout: float = 60.0,
        connect_timeout: float = 2.0,
        probe_ttl_seconds: float = 5.0,
    ) -> None:
        self.base_url = _normalize_base_url(base_url)
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.probe_ttl_seconds = probe_ttl_seconds

    def probe_reachable(
        self,
        ttl_seconds: float | None = None,
        *,
        timeout: float = 1.5,
        force: bool = False,
    ) -> bool:
        """Check if the configured local LLM endpoint is reachable (TTL-cached)."""
        ttl = self.probe_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        return probe_llm_reachable(
            self.base_url,
            timeout=timeout,
            ttl_seconds=ttl,
            force=force,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> str | None:
        """Run a synchronous chat completion against Ollama `/api/chat` or OpenAI `/v1/chat/completions`."""
        active_model = model or self.model
        req_timeout = httpx.Timeout(self.timeout, connect=self.connect_timeout)

        # 1. Try Ollama /api/chat first
        ollama_payload: dict[str, Any] = {
            "model": active_model,
            "messages": messages,
            "stream": False,
        }
        if json_mode:
            ollama_payload["format"] = "json"
        if temperature is not None:
            ollama_payload["options"] = {"temperature": float(temperature)}

        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json=ollama_payload,
                timeout=req_timeout,
            )
            if response.status_code != 404:
                response.raise_for_status()
                data = response.json()
                message = data.get("message")
                raw_content = (
                    message.get("content") if isinstance(message, dict) else None
                ) or data.get("response")
                content = str(raw_content or "").strip()
                if content:
                    return content
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            pass

        # 2. Fallback to OpenAI-compatible /v1/chat/completions
        openai_payload: dict[str, Any] = {
            "model": active_model,
            "messages": messages,
            "stream": False,
            "max_tokens": int(max_tokens),
        }
        if temperature is not None:
            openai_payload["temperature"] = float(temperature)
        if json_mode:
            openai_payload["response_format"] = {"type": "json_object"}

        try:
            response = httpx.post(
                f"{self.base_url}/v1/chat/completions",
                json=openai_payload,
                timeout=req_timeout,
            )
            response.raise_for_status()
            data = response.json()
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                content = str(msg.get("content", "")).strip()
                return content or None
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            return None
        return None

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 512,
    ) -> Iterator[str]:
        """Stream chat completion tokens from Ollama or OpenAI-compatible server."""
        active_model = model or self.model
        req_timeout = httpx.Timeout(self.timeout, connect=self.connect_timeout)

        # 1. Try streaming from Ollama /api/chat
        try:
            with httpx.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json={
                    "model": active_model,
                    "messages": messages,
                    "stream": True,
                },
                timeout=req_timeout,
            ) as resp:
                if resp.status_code == 200:
                    yielded = False
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        msg = chunk.get("message")
                        token = (
                            msg.get("content") if isinstance(msg, dict) else None
                        ) or chunk.get("response") or ""
                        if token:
                            yielded = True
                            yield str(token)
                    if yielded:
                        return
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            pass

        # 2. Fallback to non-streaming chat (yielded in chunks)
        full = self.chat(
            messages,
            model=active_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if full:
            yield full
