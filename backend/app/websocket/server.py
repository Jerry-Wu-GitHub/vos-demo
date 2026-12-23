"""WebSocket endpoint entry function."""
from fastapi import WebSocket

from ..config import Settings
from ..model_manager import ModelManager
from .session import WebSocketSession


async def serve_websocket(
    websocket: WebSocket,
    manager: ModelManager,
    settings: Settings,
) -> None:
    """Create and run a WebSocket session for one connection."""
    session = WebSocketSession(websocket, manager, settings)
    await session.run()
