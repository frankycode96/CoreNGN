"""Bounded ring-buffer SSE event bus with thread-safe cross-loop publishing.

Zero domain imports: supports both dictionary frames and typed Pydantic/dataclass
event objects with monotonic sequence counters and ``since_seq`` replay.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable
from typing import Any, Generic, TypeVar

T = TypeVar("T")


def sse_headers() -> dict[str, str]:
    """Standard Server-Sent Events response headers (no proxy buffering)."""
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }


def sse_comment_ping() -> str:
    """Render an RFC 8895 SSE comment heartbeat frame (``:ping\\n\\n``)."""
    return ":ping\n\n"


def _extract_event_seq(event: Any) -> int:
    if isinstance(event, dict):
        return int(event.get("seq", -1))
    return int(getattr(event, "seq", -1))


def _enqueue_nowait(queue: asyncio.Queue[Any], event: Any) -> None:
    """Non-blocking enqueue with drop-oldest back-pressure for bounded queues."""
    try:
        queue.put_nowait(event)
    except asyncio.QueueFull:
        try:
            queue.get_nowait()
            queue.put_nowait(event)
        except Exception:
            pass


def _invoke_callback(callback: Callable[[Any], None], event: Any) -> None:
    try:
        callback(event)
    except Exception:
        pass


class RingEventBus(Generic[T]):
    """Thread-safe and async-safe event bus with a bounded replay ring buffer.

    Supports both:
    - Queue subscribers (``queue = bus.subscribe()`` -> ``bus.unsubscribe(queue)``)
    - Callback subscribers (``unsub = bus.subscribe(callback)`` -> ``unsub()``)
    - Pre-constructed event objects or dynamically built dict events via :meth:`publish_sync`.
    """

    RING_CAPACITY = 200

    def __init__(
        self,
        max_events: int = RING_CAPACITY,
        *,
        ring_capacity: int | None = None,
        subscriber_queue_size: int = 512,
        start_seq: int = 1,
    ) -> None:
        capacity = int(ring_capacity if ring_capacity is not None else max_events)
        self._ring: deque[Any] = deque(maxlen=max(1, capacity))
        self._lock = threading.RLock()
        self._next_seq_val = int(start_seq)
        self._start_seq = int(start_seq)
        self._subscriber_queue_size = max(1, int(subscriber_queue_size))
        self._queue_subscribers: dict[
            str, tuple[asyncio.Queue[Any], asyncio.AbstractEventLoop | None]
        ] = {}
        self._callback_subscribers: list[
            tuple[Callable[[Any], None], asyncio.AbstractEventLoop | None]
        ] = []

    @property
    def seq(self) -> int:
        """Sequence number of the last emitted event (0 when none emitted yet for 1-based bus)."""
        with self._lock:
            return self._next_seq_val - 1

    @property
    def current_seq(self) -> int:
        """Next sequence number to be assigned (peek)."""
        with self._lock:
            return self._next_seq_val

    @property
    def ring_size(self) -> int:
        """Number of events currently retained in the bounded ring buffer."""
        with self._lock:
            return len(self._ring)

    def next_seq(self) -> int:
        """Atomically allocate and return the next monotonic sequence number."""
        with self._lock:
            val = self._next_seq_val
            self._next_seq_val += 1
            return val

    def publish_event(self, event: T) -> T:
        """Append a pre-built event (with ``seq`` already set) to the ring and fan out."""
        with self._lock:
            self._ring.append(event)
            q_targets = list(self._queue_subscribers.values())
            cb_targets = list(self._callback_subscribers)

        try:
            caller_loop = asyncio.get_running_loop()
        except RuntimeError:
            caller_loop = None

        for q, target_loop in q_targets:
            if (
                target_loop is not None
                and target_loop.is_running()
                and caller_loop is not target_loop
            ):
                try:
                    target_loop.call_soon_threadsafe(_enqueue_nowait, q, event)
                except RuntimeError:
                    _enqueue_nowait(q, event)
            else:
                _enqueue_nowait(q, event)

        for callback, _cb_loop in cb_targets:
            _invoke_callback(callback, event)

        return event

    def publish_sync(
        self,
        event_or_type: Any,
        thread_id: str = "default",
        node_name: str | None = None,
        status: str = "ok",
        payload: dict[str, Any] | None = None,
        **extra: Any,
    ) -> Any:
        """Publish an event synchronously from any thread or event loop.

        If ``event_or_type`` is already a mapping or structured event object (not a ``str``),
        it is assigned a monotonic ``seq`` if missing and published directly.
        Otherwise, a standard event dictionary is constructed and published.
        """
        if not isinstance(event_or_type, str):
            if isinstance(event_or_type, dict) and "seq" not in event_or_type:
                event_or_type = {**event_or_type, "seq": self.next_seq()}
            return self.publish_event(event_or_type)

        seq = self.next_seq()
        event: dict[str, Any] = {
            "event_id": uuid.uuid4().hex,
            "seq": int(seq),
            "timestamp": time.time(),
            "event_type": str(event_or_type),
            "thread_id": str(thread_id),
            "node_name": node_name,
            "status": str(status),
            "payload": dict(payload or {}),
            **extra,
        }
        return self.publish_event(event)  # type: ignore[arg-type]

    async def publish(
        self,
        event_or_type: Any,
        thread_id: str = "default",
        node_name: str | None = None,
        status: str = "ok",
        payload: dict[str, Any] | None = None,
        **extra: Any,
    ) -> Any:
        """Async wrapper around :meth:`publish_sync`."""
        return self.publish_sync(
            event_or_type,
            thread_id=thread_id,
            node_name=node_name,
            status=status,
            payload=payload,
            **extra,
        )

    def subscribe(self, callback: Callable[[T], None] | None = None) -> Any:
        """Register either a callback subscriber (returns unsubscribe fn) or a queue subscriber."""
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if callback is not None:
            entry = (callback, loop)
            with self._lock:
                self._callback_subscribers.append(entry)

            def _unsubscribe_cb() -> None:
                with self._lock:
                    try:
                        self._callback_subscribers.remove(entry)
                    except ValueError:
                        pass

            return _unsubscribe_cb

        q: asyncio.Queue[Any] = asyncio.Queue(maxsize=self._subscriber_queue_size)
        with self._lock:
            self._queue_subscribers[uuid.uuid4().hex] = (q, loop)
        return q

    def unsubscribe(self, queue: asyncio.Queue[Any]) -> None:
        """Remove a queue subscriber."""
        with self._lock:
            for key in [k for k, (q, _) in self._queue_subscribers.items() if q is queue]:
                del self._queue_subscribers[key]

    def replay(self, since_seq: int | None = None) -> list[T]:
        """Return events from the ring buffer (oldest first), optionally with ``seq > since_seq``."""
        with self._lock:
            items = list(self._ring)
        if since_seq is None:
            return [dict(e) if isinstance(e, dict) else e for e in items]
        cutoff = int(since_seq)
        return [
            (dict(e) if isinstance(e, dict) else e)
            for e in items
            if _extract_event_seq(e) > cutoff
        ]

    async def stream(
        self, queue: asyncio.Queue[Any], replay_count: int = 0
    ) -> AsyncIterator[Any]:
        """Yield events from a subscriber queue as an infinite async iterator."""
        while True:
            event = await queue.get()
            yield event

    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._queue_subscribers) + len(self._callback_subscribers)
