"""Thread-safe async pub/sub event bus and engine log ring buffer."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Literal

from collabchat_backend.schemas import EngineLogEntry


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


class EventBus:
    """In-memory pub/sub bus for SSE clients and ring-buffered engine logs."""

    def __init__(self, max_logs: int = 500) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._logs: deque[EngineLogEntry] = deque(maxlen=max_logs)
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind the primary asyncio event loop for thread-safe publishes."""
        self._loop = loop

    def _enqueue_all(self, event: dict[str, Any]) -> None:
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                # Drop oldest message so slow consumers never block producers.
                try:
                    queue.get_nowait()
                    queue.put_nowait(event)
                except asyncio.QueueEmpty:
                    pass

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        """Publish an event to all active SSE subscribers (safe from worker threads)."""
        event = {"event": event_type, "data": payload}
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if self._loop is not None and self._loop.is_running() and running_loop is not self._loop:
            self._loop.call_soon_threadsafe(self._enqueue_all, event)
            return

        if running_loop is not None and self._loop is None:
            self._loop = running_loop

        self._enqueue_all(event)

    def add_log(
        self,
        level: Literal["info", "warn", "error", "debug"],
        source: str,
        message: str,
    ) -> EngineLogEntry:
        """Append a structured log entry to the ring buffer and broadcast it."""
        entry = EngineLogEntry(
            timestamp=utc_now_iso(),
            level=level,
            source=source,
            message=message,
        )
        self._logs.append(entry)
        self.publish("engine_log", entry.model_dump())
        return entry

    def get_logs(self, limit: int = 200) -> list[EngineLogEntry]:
        """Return the most recent engine log entries."""
        if limit <= 0:
            return []
        items = list(self._logs)
        return items[-limit:]

    def clear_logs(self) -> int:
        """Clear all buffered engine log entries and return removed count."""
        count = len(self._logs)
        self._logs.clear()
        return count

    @contextmanager
    def subscription(self, queue_size: int = 256) -> Iterator[asyncio.Queue[dict[str, Any]]]:
        """Register a queue that receives every published event while the context is open."""
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=queue_size)
        self._subscribers.add(queue)
        try:
            yield queue
        finally:
            self._subscribers.discard(queue)


event_bus = EventBus()
