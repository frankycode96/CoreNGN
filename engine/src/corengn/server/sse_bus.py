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
    """Thread-safe & async-safe pub/sub broker for live tracer events."""

    RING_CAPACITY = 200

    def __init__(self, ring_capacity: int = RING_CAPACITY, subscriber_queue_size: int = 512):
        self._ring: Deque[dict[str, Any]] = deque(maxlen=max(1, int(ring_capacity)))
        self._subscribers: dict[str, tuple[asyncio.Queue, Optional[asyncio.AbstractEventLoop]]] = {}
        self._seq = 0
        self._lock = threading.Lock()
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

        Safe to call from synchronous worker threads or event-loop coroutines: cross-thread
        delivery uses ``loop.call_soon_threadsafe(_enqueue_nowait, queue, event)``.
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
            targets = list(self._subscribers.values())

        try:
            caller_loop = asyncio.get_running_loop()
        except RuntimeError:
            caller_loop = None

        for queue, target_loop in targets:
            if target_loop is not None and target_loop.is_running() and caller_loop is not target_loop:
                try:
                    target_loop.call_soon_threadsafe(_enqueue_nowait, queue, event)
                except RuntimeError:
                    _enqueue_nowait(queue, event)
            else:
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
        """Register a new subscriber queue bound to the caller's running event loop (if any)."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=self._subscriber_queue_size)
        try:
            loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        with self._lock:
            self._subscribers[uuid.uuid4().hex] = (queue, loop)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        """Remove a subscriber; subsequent events will no longer be delivered."""
        with self._lock:
            for key in [k for k, (q, _) in self._subscribers.items() if q is queue]:
                del self._subscribers[key]

    def replay(self, since_seq: Optional[int] = None) -> list[dict[str, Any]]:
        """Return a snapshot of the bounded ring buffer (oldest → newest), optionally after ``since_seq``."""
        with self._lock:
            if since_seq is None:
                return [dict(evt) for evt in self._ring]
            cutoff = int(since_seq)
            return [dict(evt) for evt in self._ring if int(evt.get("seq", -1)) > cutoff]

    async def stream(
        self, queue: asyncio.Queue, replay_count: int = 0
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield events from a subscriber queue as an infinite async iterator."""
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


def sse_comment_ping() -> str:
    """Render an SSE comment heartbeat frame (`:ping`)."""
    return ":ping\n\n"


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
