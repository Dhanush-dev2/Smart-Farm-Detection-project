"""In-memory WebSocket connection manager for live event push notifications."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from starlette.websockets import WebSocket


class EventBroadcaster:
    """Tracks connected WebSocket clients and broadcasts JSON messages."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)

    @property
    def client_count(self) -> int:
        return len(self._connections)

    async def broadcast(self, message: dict[str, Any]) -> int:
        """Send JSON to all active clients; prune disconnected sockets."""
        payload = json.dumps(message, default=str)
        async with self._lock:
            targets = list(self._connections)

        dead: list[WebSocket] = []
        sent = 0
        for ws in targets:
            try:
                await ws.send_text(payload)
                sent += 1
            except Exception:
                dead.append(ws)

        if dead:
            async with self._lock:
                for ws in dead:
                    self._connections.discard(ws)
        return sent
