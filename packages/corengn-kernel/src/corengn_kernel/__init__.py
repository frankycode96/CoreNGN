"""corengn_kernel — Shared domain-agnostic infrastructure primitives.

Provides four orthogonal building blocks shared across local-first engines:
- :mod:`corengn_kernel.storage`: SQLite WAL connection pool, mount safety guard,
  float32 vector serialization, vectorized NumPy cosine similarity, and RRF fusion.
- :mod:`corengn_kernel.sse`: Bounded ring-buffer event bus with monotonic sequence
  numbers, thread-safe cross-loop publishing, and SSE transport helpers.
- :mod:`corengn_kernel.llm`: Dual-protocol (Ollama / OpenAI-compatible) local LLM
  client with streaming and TTL-cached reachability probing.
- :mod:`corengn_kernel.security`: Loopback daemon security middleware (TrustedHost,
  CORS, constant-time Bearer token auth), JSON Content-Type CSRF guard, and DNS-aware
  SSRF URL validation.
"""

from __future__ import annotations

from .llm import LocalLLMClient, clear_llm_probe_cache, probe_llm_reachable
from .security import (
     ALLOWED_LOOPBACK_HOSTS,
    DEFAULT_LOOPBACK_CORS_ORIGINS,
    SSRFError,
    configure_local_daemon_security,
    is_blocked_ip,
    require_json_content_type,
    validate_public_http_url,
)
from .sse import RingEventBus, sse_comment_ping, sse_headers
from .storage import (
    ConnectionPool,
    PoolExhaustedError,
    RemoteMountError,
    SQLiteWALPool,
    assert_local_storage,
    cosine_matrix_scores,
    detect_sqlite_vec_platform_guidance,
    pack_f32,
    rrf_fuse,
    sqlite_cosine_similarity,
    unpack_f32,
    unpack_f32_list,
    validate_sql_identifier,
)

__version__ = "0.1.0"

__all__ = [
    "ALLOWED_LOOPBACK_HOSTS",
    "ConnectionPool",
    "DEFAULT_LOOPBACK_CORS_ORIGINS",
    "LocalLLMClient",
    "PoolExhaustedError",
    "RemoteMountError",
    "RingEventBus",
    "SQLiteWALPool",
    "SSRFError",
    "__version__",
    "assert_local_storage",
    "clear_llm_probe_cache",
    "configure_local_daemon_security",
    "cosine_matrix_scores",
    "detect_sqlite_vec_platform_guidance",
    "is_blocked_ip",
    "pack_f32",
    "probe_llm_reachable",
    "require_json_content_type",
    "rrf_fuse",
    "sqlite_cosine_similarity",
    "sse_comment_ping",
    "sse_headers",
    "unpack_f32",
    "unpack_f32_list",
    "validate_public_http_url",
    "validate_sql_identifier",
]
