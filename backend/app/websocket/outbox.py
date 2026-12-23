"""Thread-safe outbound message queue for WebSocket sessions."""
import asyncio
import json
from typing import Any

from fastapi import WebSocket


class MessageOutbox:
    """Serialize JSON and binary messages onto one WebSocket sender loop."""

    def __init__(
        self,
        websocket: WebSocket,
        event_loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Bind the outbox to a WebSocket and its owning event loop."""
        self.websocket = websocket
        self.event_loop = event_loop
        self.queue: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        self.closed = False

    def enqueue_text_from_thread(self, message: dict[str, Any]) -> None:
        """Queue a JSON text message from a worker thread."""
        if self.closed:
            return
        text = json.dumps(message, ensure_ascii=False)
        self.event_loop.call_soon_threadsafe(self.queue.put_nowait, text)

    def enqueue_bytes_from_thread(self, data: bytes) -> None:
        """Queue a binary message from a worker thread."""
        if self.closed:
            return
        self.event_loop.call_soon_threadsafe(self.queue.put_nowait, data)

    async def send_text(self, message: dict[str, Any]) -> None:
        """Queue a JSON text message on the event loop."""
        await self.queue.put(json.dumps(message, ensure_ascii=False))

    async def send_bytes(self, data: bytes) -> None:
        """Queue a binary message on the event loop."""
        await self.queue.put(data)

    async def sender_loop(self) -> None:
        """Send queued messages until the queue receives a close sentinel."""
        while True:
            item = await self.queue.get()
            if item is None:
                return
            try:
                if isinstance(item, (bytes, bytearray)):
                    await self.websocket.send_bytes(bytes(item))
                else:
                    await self.websocket.send_text(item)
            except Exception:
                self.closed = True
                return

    def close(self) -> None:
        """Mark the outbox closed and wake the sender loop."""
        self.closed = True
        try:
            self.event_loop.call_soon_threadsafe(
                self.queue.put_nowait,
                None,
            )
        except Exception:
            pass
