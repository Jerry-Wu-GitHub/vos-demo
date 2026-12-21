"""FastAPI application: WebSocket demo endpoint and built frontend static files."""
from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .constants import BASE_MODEL_LABELS, SCHEME_LABELS
from .model_manager import ModelManager
from .ws import serve_websocket

logger = logging.getLogger("vos_demo")

settings = get_settings()
manager = ModelManager(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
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


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "idle_timeout_seconds": settings.idle_timeout_seconds,
        "models": manager.status(),
    }


@app.get("/api/options")
async def options():
    return {
        "base_models": [
            {"value": key, "label": label} for key, label in BASE_MODEL_LABELS.items()
        ],
        "schemes": [
            {"value": key, "label": label} for key, label in SCHEME_LABELS.items()
        ],
    }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await serve_websocket(ws, manager, settings)


_dist = Path(settings.frontend_dist_dir)
if _dist.exists() and (_dist / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(_dist), html=True), name="frontend")
else:
    @app.get("/")
    async def missing_frontend():
        return JSONResponse({
            "message": "frontend/dist not found. Build with: cd frontend && npm install && npm run build"
        })
