"""corengn/api/events.py — Real-time tracer event bus for the CoreNGN daemon.

.. deprecated:: 0.3.x
    The canonical implementation now lives in :class:`corengn.server.sse_bus.TracerEventBus`.
    This module re-exports it so existing import paths (``from corengn.api.events import
    TracerEventBus``) keep working unchanged. New code should import from
    :mod:`corengn.server.sse_bus` directly.

Implements a thread-safe and async-safe publish/subscribe broker that fans out live
``TracerEvent`` frames to every concurrent WebSocket (``/ws/tracer``) and SSE
(``/ws/tracer/sse``, ``/telemetry/stream``) subscriber.

Design invariants:
* **Bounded ring buffer** — the last :attr:`RING_CAPACITY <corengn.server.sse_bus.TracerEventBus.RING_CAPACITY>`
  events are retained so a freshly connected client can replay recent history before going live.
* **Monotonic sequence** — every event carries an ever-increasing ``seq`` integer, giving
  subscribers a deterministic total order across threads and transports.
* **Sync + async publishers** — :meth:`publish_sync <corengn.server.sse_bus.TracerEventBus.publish_sync>`
  is safe to call from synchronous LangGraph nodes or SQLite hooks (it never blocks on I/O), while the coroutine
  :meth:`publish <corengn.server.sse_bus.TracerEventBus.publish>` awaits delivery for callers that run inside the
  event loop. Both funnel through a single internal path so ordering and ring-buffer state stay consistent
  regardless of entry point.

The bus is deliberately dependency-free (no asyncio requirement at import time): async
subscribers are plain coroutines, and each subscriber owns its own bounded queue so one
slow consumer can never stall the others.
"""

from __future__ import annotations

# Canonical implementation lives in corengn.server.sse_bus; re-export for backward compat.
from corengn.server.sse_bus import (  # noqa: F401
    TracerEventBus,
    _enqueue_nowait,
)

__all__ = ["TracerEventBus"]
