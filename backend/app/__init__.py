"""FastAPI application: WebSocket demo endpoint and built frontend static files."""
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette import status

from .config import Settings, get_settings
from .constants import BASE_MODEL_LABELS, SCHEME_LABELS
from .model_manager import ModelManager
from .schemas import (
    ApiResponse,
    HealthDataSchema,
    MessageDataSchema,
    OptionItemSchema,
    OptionsDataSchema,
)
from .websocket import serve_websocket

logger = logging.getLogger("vos_demo")

settings: Settings = get_settings()
manager = ModelManager(settings)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Ensure session storage exists and release models on shutdown."""
    Path(settings.session_dir).mkdir(parents=True, exist_ok=True)
    logger.info("vos-demo started on %s:%s", settings.host, settings.port)
    yield
    manager.shutdown()


app = FastAPI(title="VOS Demo", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", status_code=status.HTTP_200_OK)
async def health() -> ApiResponse[HealthDataSchema]:
    """Return service health and currently loaded model status."""
    return ApiResponse(
        data=HealthDataSchema(
            status="ok",
            idle_timeout_seconds=settings.idle_timeout_seconds,
            models=manager.status(),
        )
    )


@app.get("/api/options", status_code=status.HTTP_200_OK)
async def options() -> ApiResponse[OptionsDataSchema]:
    """Return selectable base models and optimization schemes."""
    return ApiResponse(
        data=OptionsDataSchema(
            base_models=[
                OptionItemSchema(value=key, label=label)
                for key, label in BASE_MODEL_LABELS.items()
            ],
            schemes=[
                OptionItemSchema(value=key, label=label)
                for key, label in SCHEME_LABELS.items()
            ],
        )
    )


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Serve the live video segmentation WebSocket endpoint."""
    await serve_websocket(websocket, manager, settings)


frontend_dist_path = Path(settings.frontend_dist_dir)
if frontend_dist_path.exists() and (frontend_dist_path / "index.html").exists():
    app.mount(
        "/",
        StaticFiles(directory=str(frontend_dist_path), html=True),
        name="frontend",
    )
else:

    @app.get("/", status_code=status.HTTP_200_OK)
    async def missing_frontend() -> ApiResponse[MessageDataSchema]:
        """Report how to build the frontend when dist output is absent."""
        return ApiResponse(
            data=MessageDataSchema(
                message=(
                    "frontend/dist not found. "
                    "Build with: cd frontend && npm install && npm run build"
                )
            )
        )
