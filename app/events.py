"""In-process publish/subscribe for Server-Sent Events: every open dashboard gets new reports pushed instantly."""

from __future__ import annotations

import asyncio
import itertools
import json


class EventBus:
    def __init__(self, queue_size: int = 200):
        self._subscribers: set[asyncio.Queue] = set()
        self._ids = itertools.count(1)
        self._queue_size = queue_size

    @property
    def subscribers(self) -> int:
        return len(self._subscribers)

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(self._queue_size)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue):
        self._subscribers.discard(q)

    def is_subscribed(self, q: asyncio.Queue) -> bool:
        return q in self._subscribers

    def publish(self, event: str, data: dict):
        """Call from the event loop. A dashboard that stops reading is dropped instead of blocking everyone."""
        message = f"id: {next(self._ids)}\nevent: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"
        for q in list(self._subscribers):
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:
                self._subscribers.discard(q)
