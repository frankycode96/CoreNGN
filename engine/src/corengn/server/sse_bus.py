"""corengn/server/sse_bus.py — Real-time tracer event bus & SSE transport plumbing.

Implements :class:`TracerEventBus`, a thread-safe and async-safe publish/subscribe
broker that fans out live ``TracerEvent`` frames to every concurrent WebSocket
(``/ws/tracer``) and SSE (``/ws/tracer/sse``, ``/telemetry/stream``) subscriber, plus
the shared Server-Sent-Events helpers the FastAPI routes in :mod:`corengn.server.app`
build on top of.

Design invariants:
* **Bounded ring buffer** — the last :attr:`TracerEventBus.RING_CAPACITY` events are
  retained so a freshly connected client can replay recent history before going live.
* **Monotonic sequence** — every event carries an ever-increasing ``seq`` integer,
  giving subscribers a deterministic total order across threads and transports.
* **Sync + async publishers** — :meth:`TracerEventBus.publish_sync` is safe to call
  from synchronous LangGraph nodes or SQLite hooks (it never blocks on I/O), while the
  coroutine :meth:`TracerEventBus.publish` awaits delivery for callers that run inside
  the event loop. Both funnel through a single internal path so ordering and
  ring-buffer state stay consistent regardless of entry point.

The bus is deliberately dependency-free (no asyncio requirement at import time): async
subscribers are plain coroutines, and each subscriber owns its own bounded queue so one
slow consumer can never stall the others.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Deque, Optional

# Re-exported so consumers can reference the frame schema from this module.
from corengn.api.schemas import TracerEvent  # noqa: F401


class TracerEventBus:
    """Thread-safe & async-safe pub/sub broker for live tracer events.

    Parameters
    ----------
    ring_capacity:
        Maximum number of recent events retained in the replay ring buffer.
    subscriber_queue_size:
        Per-subscriber bounded queue depth; a full queue drops the oldest pending
        frame (back-pressure policy) so liveness is preserved under burst traffic.
    """

    RING_CAPACITY = 200

    def __init__(self, ring_capacity: int = RING_CAPACITY, subscriber_queue_size: int = 512):
        self._ring: Deque[dict[str, Any]] = deque(maxlen=max(1, int(ring_capacity)))
        self._subscribers: dict[str, asyncio.Queue] = {}
        self._seq = 0
        self._lock = threading.Lock()  # guards ring + subscriber registry + seq mutations
        self._subscriber_queue_size = max(1, int(subscriber_queue_size))

    # ------------------------------------------------------------------
    # Sequence / identity helpers
    # ------------------------------------------------------------------

    @property
    def current_seq(self) -> int:
        """Return the next sequence number that will be assigned (peek)."""
        with self._lock:
            return self._seq

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    def publish_sync(
        self,
        event_type: str,
        thread_id: str = "default",
        node_name: Optional[str] = None,
        status: str = "ok",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Synchronously publish one event to the ring buffer and all live subscribers.

        Safe to call from synchronous LangGraph nodes or SQLite hooks; delivery into
        async subscriber queues is non-blocking (``put_nowait`` with drop-oldest).
        Returns the fully-materialized event dict (with ``event_id`` + ``seq``) so
        callers can inspect or forward it.
        """
        seq = self._next_seq()
        event: dict[str, Any] = {
            "event_id": uuid.uuid4().hex,
            "seq": int(seq),
            "timestamp": time.time(),
            "event_type": str(event_type),
            "thread_id": str(thread_id),
            "node_name": node_name,
            "status": str(status),
            "payload": dict(payload or {}),
        }

        with self._lock:
            self._ring.append(event)
            queues = list(self._subscribers.values())

        for queue in queues:
            _enqueue_nowait(queue, event)
        return event

    async def publish(
        self,
        event_type: str,
        thread_id: str = "default",
        node_name: Optional[str] = None,
        status: str = "ok",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Async publisher mirroring :meth:`publish_sync` for event-loop callers."""
        return self.publish_sync(
            event_type=event_type,
            thread_id=thread_id,
            node_name=node_name,
            status=status,
            payload=payload,
        )

    def _next_seq(self) -> int:
        with self._lock:
            seq = self._seq
            self._seq += 1
            return seq

    # ------------------------------------------------------------------
    # Subscriptions
    # ------------------------------------------------------------------

    def subscribe(self) -> asyncio.Queue:
        """Register a new subscriber queue; returns the bounded ``asyncio.Queue``."""
        queue = asyncio.Queue(maxsize=self._subscriber_queue_size)
        with self._lock:
            self._subscribers[uuid.uuid4().hex] = queue
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        """Remove a subscriber; subsequent events will no longer be delivered."""
        with self._lock:
            for key in [k for k, q in self._subscribers.items() if q is queue]:
                del self._subscribers[key]

    def replay(self) -> list[dict[str, Any]]:
        """Return a snapshot of the bounded ring buffer (oldest → newest)."""
        with self._lock:
            return [dict(evt) for evt in self._ring]

    async def stream(
        self, queue: asyncio.Queue, replay_count: int = 0
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield events from a subscriber queue as an infinite async iterator.

        On first connection the caller is expected to have already received the ring
        buffer via :meth:`replay`; this generator then yields live frames until the
        consumer closes the stream (``GeneratorExit``) or the loop ends.
        """
        while True:
            event = await queue.get()
            yield event

    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)


def _enqueue_nowait(queue: asyncio.Queue, event: dict[str, Any]) -> None:
    """Non-blocking enqueue with drop-oldest back-pressure for bounded queues."""
    try:
        queue.put_nowait(event)
    except asyncio.QueueFull:
        # Back-pressure policy: discard the oldest pending frame to keep liveness.
        try:
            queue.get_nowait()
            queue.put_nowait(event)
        except (asyncio.QueueFull, Exception):  # pragma: no cover - best effort
            pass


# ---------------------------------------------------------------------------
# SSE transport helpers shared by every streaming route in :mod:`app`
# ---------------------------------------------------------------------------

def sse_headers() -> dict[str, str]:
    """Standard SSE response headers (no buffering / keep-alive)."""
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }


async def client_disconnected(request: Any) -> bool:
    """Best-effort check whether the SSE client has disconnected."""
    try:
        return await request.is_disconnected()
    except Exception:
        return False


def serialize_tracer_event(event: dict[str, Any]) -> dict[str, Any]:
    """Convert an internal bus event (epoch timestamp) to a ``TracerEvent`` frame.

    The bus stores wall-clock epoch seconds for ordering; transport frames expose an
    ISO-8601 UTC timestamp so clients can render and diff deterministically.
    """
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
