"""corengn/server/sse_bus.py — Real-time tracer event bus & SSE transport plumbing.

Implements :class:`TracerEventBus`, a thread-safe and async-safe publish/subscribe
broker that fans out live ``TracerEvent`` frames to every concurrent WebSocket
(``/ws/tracer``, ``/ws``) and SSE (``/ws/tracer/sse``, ``/telemetry/stream``) subscriber.

Design invariants:
* **Bounded ring buffer** — the last :attr:`TracerEventBus.RING_CAPACITY` events are
  retained so a freshly connected client can replay recent history (optionally filtered
  by ``since_seq``) before going live.
* **Monotonic sequence** — every event carries an ever-increasing ``seq`` integer.
* **Thread-safe cross-loop delivery** — :meth:`TracerEventBus.publish_sync` dispatches
  to subscriber ``asyncio.Queue`` instances via ``loop.call_soon_threadsafe(...)`` when
  invoked from worker threads (e.g. ``asyncio.to_thread`` or ``run_in_executor``).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from corengn_kernel.sse import (
    RingEventBus,
)
from corengn_kernel.sse import _enqueue_nowait as _enqueue_nowait
from corengn_kernel.sse import sse_comment_ping as sse_comment_ping
from corengn_kernel.sse import sse_headers as sse_headers

# Re-exported so consumers can reference the frame schema from this module.
from corengn.api.schemas import TracerEvent  # noqa: F401


class TracerEventBus(RingEventBus[dict[str, Any]]):
    """Thread-safe & async-safe pub/sub broker for live tracer events (backed by `RingEventBus`)."""

    RING_CAPACITY = 200

    def __init__(self, ring_capacity: int = RING_CAPACITY, subscriber_queue_size: int = 512):
        super().__init__(
            max_events=ring_capacity,
            ring_capacity=ring_capacity,
            subscriber_queue_size=subscriber_queue_size,
            start_seq=0,
        )

    def publish_sync(
        self,
        event_or_type: Any = None,
        thread_id: str = "default",
        node_name: str | None = None,
        status: str = "ok",
        payload: dict[str, Any] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Synchronously publish one event to the ring buffer and all live subscribers."""
        # Keep the original keyword for existing tracer callers.
        if event_or_type is None:
            if "event_type" not in extra:
                raise TypeError("A tracer event or event type is required")
            event_or_type = extra.pop("event_type")
        return super().publish_sync(
            event_or_type,
            thread_id=thread_id,
            node_name=node_name,
            status=status,
            payload=payload,
            **extra,
        )

    async def publish(
        self,
        event_or_type: Any = None,
        thread_id: str = "default",
        node_name: str | None = None,
        status: str = "ok",
        payload: dict[str, Any] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Async publisher mirroring :meth:`publish_sync` for event-loop callers."""
        return self.publish_sync(
            event_or_type,
            thread_id=thread_id,
            node_name=node_name,
            status=status,
            payload=payload,
            **extra,
        )


async def client_disconnected(request: Any) -> bool:
    """Best-effort check whether the SSE client has disconnected."""
    try:
        return await request.is_disconnected()
    except Exception:
        return False


def serialize_tracer_event(event: dict[str, Any]) -> dict[str, Any]:
    """Convert an internal bus event (epoch timestamp) to a ``TracerEvent`` frame."""
    try:
        ts = datetime.fromtimestamp(float(event.get("timestamp", 0.0)), tz=timezone.utc)
    except (ValueError, OSError, TypeError):
        ts = datetime.now(timezone.utc)
    return {
        "event_id": str(event.get("event_id", "")),
        "seq": int(event.get("seq", 0)),
        "timestamp": ts.isoformat(),
        "event_type": str(event.get("event_type", "")),
        "thread_id": str(event.get("thread_id", "")),
        "node_name": event.get("node_name"),
        "status": str(event.get("status", "ok")),
        "payload": dict(event.get("payload") or {}),
    }


def sse_event_frame(event: dict[str, Any]) -> str:
    """Render one serialized tracer event as a single SSE ``data:`` frame."""
    return f"data: {json.dumps(serialize_tracer_event(event))}\n\n"
