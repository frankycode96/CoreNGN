"""corengn/api/server.py — Hindsight-compatible REST adapter & telemetry daemon.

.. deprecated:: 0.3.x
    The implementation now lives in the :mod:`corengn.server` subpackage:

    * :class:`~corengn.server.hindsight_adapter.CoreNGNServerContext` + protocol bridge
      (``RECALL_TOKEN_CEILING``, ``MENTAL_MODEL_TO_CATEGORY``, transient-reasoning
      stripping, branch isolation).
    * :class:`~corengn.server.sse_bus.TracerEventBus` — real-time tracer event bus with
      ring-buffer replay and SSE transport helpers.
    * :func:`~corengn.server.app.create_app` — the FastAPI application factory wiring
      every route (``/recall``, ``/retain``, ``/health``, ``/models``, ``/ws/tracer``,
      ``/telemetry/stream``, ``/pipeline/*``, ``/memory/*``).

This module is a thin re-export shim kept so that existing import paths
(``from corengn.api.server import create_app, CoreNGNServerContext, ...``) continue to
work unchanged for tests, the CLI (``corengn serve``), and dashboards. New code should
import from :mod:`corengn.server` directly.

Implements the CoreNGN Exobrain HTTP surface (Phase A):

* ``GET /recall`` + ``POST /recall``  — hybrid FTS5 BM25 + CPU vector cosine + RRF
  (k=60) recall mapped onto mental models with a strict **< 300 token** ceiling.
* ``POST /retain``                    — transient-reasoning stripping, System-1 gating
  (route/score/noul + 5-layer AST sandbox when Python code is detected), and atomic
  persistence into the SQLite WAL tiers.
* ``GET /health`` + ``GET /models``   — zero-VRAM health probe & mental-model registry.
* ``/ws/tracer`` (WebSocket)          — live TracerEvent frames with ring-buffer replay
  plus client commands (``ping``, ``intercept``, ``resume``).
* ``/ws/tracer/sse`` + ``/telemetry/stream`` — SSE variants of the same event bus.
* Pipeline & curation endpoints       — ``/pipeline/run|intercept|resume``,
  ``/memory/facts|episodes|pin|forget|prune|explain`` for Phase C/D UI binding.

All persistence flows through :class:`agent_bridge.memory.engine.LocalMemoryEngine`
(SQLite WAL, CPU-only embeddings) and the database path is asserted local via
:func:`corengn.storage.engine.assert_local_storage`. Zero VRAM by construction.
"""

from __future__ import annotations

# Canonical implementation lives in corengn.server; re-export for backward compat.
from corengn.server.app import (  # noqa: F401
    _apply_intercept,
    _apply_resume,
    _drive_pipeline,
    create_app,
)
from corengn.server.hindsight_adapter import (
    DEFAULT_MENTAL_MODEL,
    MENTAL_MODEL_TO_CATEGORY,
    RECALL_TOKEN_CEILING,
    CoreNGNServerContext,
    detect_python_code,
    strip_transient_reasoning,
)
from corengn.server.sse_bus import (  # noqa: F401
    TracerEventBus,
    _enqueue_nowait,
)
from corengn.server.sse_bus import client_disconnected as _client_disconnected  # noqa: F401 - compatibility export
from corengn.server.sse_bus import sse_headers as _SSE_HEADERS  # noqa: F401 - compatibility export

__all__ = [
    "DEFAULT_MENTAL_MODEL",
    "MENTAL_MODEL_TO_CATEGORY",
    "RECALL_TOKEN_CEILING",
    "CoreNGNServerContext",
    "TracerEventBus",
    "create_app",
    "detect_python_code",
    "strip_transient_reasoning",
]
