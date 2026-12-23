"""WebSocket session: live frame upload, SAM3 first-frame prompt and streaming inference."""
import asyncio
import json
import logging
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import WebSocket, WebSocketDisconnect

from ..config import Settings
from ..constants import BASE_MODEL_LABELS, SCHEME_LABELS
from ..model_manager import ModelManager
from ..protocol import decode_packet, encode_packet
from ..sam.stream import (
    FrameStore,
    SessionCancelledError,
    decode_mask_png,
    encode_mask_png,
)
from .outbox import MessageOutbox
from .workers import (
    run_inference_worker,
    run_start_worker,
    run_start_with_mask_worker,
)

logger = logging.getLogger("vos_demo.websocket.session")


class WebSocketSession:
    """One frontend WebSocket connection and its active inference session."""

    def __init__(
        self,
        websocket: WebSocket,
        manager: ModelManager,
        settings: Settings,
    ) -> None:
        """Initialize session state and outbound message queue."""
        self.websocket = websocket
        self.manager = manager
        self.settings = settings
        self.event_loop = asyncio.get_running_loop()
        self.outbox = MessageOutbox(websocket, self.event_loop)
        self.state_lock = threading.Lock()
        self.generation = 0
        self.cancel_event = threading.Event()
        self.frame_store: FrameStore | None = None
        self.base_model_key: str | None = None
        self.scheme: str | None = None
        self.prompt: dict[str, Any] | None = None
        self.phase = "idle"
        self.worker_thread: threading.Thread | None = None
        self.total_frames = 0

    def is_alive(self, generation: int) -> bool:
        """Return whether a worker generation is still current and uncancelled."""
        return (
            self.generation == generation
            and not self.cancel_event.is_set()
        )

    def set_phase(self, phase: str) -> None:
        """Update the session phase under the state lock."""
        with self.state_lock:
            self.phase = phase

    def get_phase(self) -> str:
        """Read the current session phase under the state lock."""
        with self.state_lock:
            return self.phase

    def set_phase_for_generation(
        self,
        generation: int,
        phase: str,
    ) -> bool:
        """Update phase only when the generation is still current."""
        with self.state_lock:
            if self.generation != generation:
                return False
            self.phase = phase
            return True

    def send_status(
        self,
        stage: str,
        message: str,
        **extra: Any,
    ) -> None:
        """Send a status JSON message from a worker thread."""
        payload: dict[str, Any] = {
            "type": "status",
            "stage": stage,
            "message": message,
        }
        payload.update(extra)
        self.outbox.enqueue_text_from_thread(payload)

    def send_error(self, message: object) -> None:
        """Send an error JSON message from a worker thread."""
        self.outbox.enqueue_text_from_thread(
            {
                "type": "error",
                "message": str(message),
            }
        )

    def spawn_worker(
        self,
        worker_function: Callable[..., None],
        generation: int,
        *arguments: Any,
    ) -> None:
        """Start a background worker thread for the given generation."""
        thread = threading.Thread(
            target=self.run_worker,
            args=(worker_function, generation, arguments),
            daemon=True,
        )
        with self.state_lock:
            self.worker_thread = thread
        thread.start()

    def run_worker(
        self,
        worker_function: Callable[..., None],
        generation: int,
        arguments: tuple[Any, ...],
    ) -> None:
        """Execute a worker function and report unexpected failures."""
        try:
            worker_function(self, generation, *arguments)
        except Exception:
            logger.exception("session worker crashed")
            if self.is_alive(generation):
                self.send_error("后端处理失败")
                self.set_phase("failed")

    def reset_session(self) -> None:
        """Cancel the current generation and clear session state."""
        with self.state_lock:
            self.generation += 1
            self.cancel_event.set()
            old_store = self.frame_store
            self.frame_store = None
            self.phase = "idle"
            self.base_model_key = None
            self.scheme = None
            self.prompt = None
            self.total_frames = 0
            self.cancel_event = threading.Event()
        if old_store is not None:
            old_worker = self.worker_thread
            if old_worker is not None and old_worker.is_alive():
                old_store.close()
            else:
                old_store.cleanup()
        with self.state_lock:
            self.worker_thread = None

    async def run(self) -> None:
        """Accept the WebSocket and process messages until disconnect."""
        await self.websocket.accept()
        sender_task = asyncio.create_task(self.outbox.sender_loop())
        try:
            while True:
                message = await self.websocket.receive()
                kind = message.get("type")
                if kind == "websocket.disconnect":
                    break
                if message.get("text") is not None:
                    try:
                        payload = json.loads(message["text"])
                    except Exception:
                        continue
                    await self.handle_text(payload)
                elif message.get("bytes") is not None:
                    await self.handle_binary(message["bytes"])
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("websocket receive error")
        finally:
            self.shutdown()
            self.outbox.close()
            try:
                await asyncio.wait_for(sender_task, timeout=2.0)
            except Exception:
                sender_task.cancel()

    def shutdown(self) -> None:
        """Cancel workers and clean up the active frame store."""
        with self.state_lock:
            self.generation += 1
            self.cancel_event.set()
            frame_store = self.frame_store
            worker = self.worker_thread
            self.frame_store = None
            self.phase = "idle"
        if frame_store is not None:
            if worker is not None and worker.is_alive():
                frame_store.close()
            else:
                frame_store.cleanup()

    async def handle_text(self, payload: dict[str, Any]) -> None:
        """Handle a JSON control message from the frontend."""
        message_type = payload.get("type")
        if message_type == "ping":
            await self.outbox.send_text({"type": "pong"})
        elif message_type == "start":
            self.handle_start(payload)
        elif message_type == "end_stream":
            frame_store = self.frame_store
            if frame_store is not None:
                frame_store.mark_end()
        elif message_type == "reopen_stream":
            frame_store = self.frame_store
            if frame_store is not None:
                frame_store.reopen()
        elif message_type == "reset":
            self.reset_session()
            await self.outbox.send_text(
                {
                    "type": "status",
                    "stage": "reset",
                    "message": "会话已重置",
                }
            )
        else:
            await self.outbox.send_text(
                {
                    "type": "error",
                    "message": f"unknown message: {message_type}",
                }
            )

    async def handle_binary(self, data: bytes) -> None:
        """Decode and dispatch a binary packet from the frontend."""
        try:
            header, payload = decode_packet(data)
        except Exception as error:
            await self.outbox.send_text(
                {
                    "type": "error",
                    "message": f"invalid packet: {error}",
                }
            )
            return
        message_type = header.get("type")
        if message_type == "first_frame":
            await self.handle_first_frame(header, payload)
        elif message_type == "frame":
            await self.handle_frame(header, payload)
        elif message_type == "confirm_mask":
            await self.handle_confirm_mask(header, payload)
        elif message_type == "start_with_mask":
            await self.handle_start_with_mask(header, payload)
        else:
            await self.outbox.send_text(
                {
                    "type": "error",
                    "message": f"unknown binary message: {message_type}",
                }
            )

    async def handle_first_frame(
        self,
        header: dict[str, Any],
        payload: bytes,
    ) -> None:
        """Create a new frame store session and write the first frame."""
        width = int(header.get("width") or 0)
        height = int(header.get("height") or 0)
        total_frames = int(header.get("total_frames") or 0)
        try:
            frames_per_second = float(header.get("fps") or 10)
        except (TypeError, ValueError):
            frames_per_second = 10.0
        if width <= 0 or height <= 0 or total_frames <= 0:
            await self.outbox.send_text(
                {"type": "error", "message": "首帧元数据无效"}
            )
            return
        if not payload:
            await self.outbox.send_text(
                {"type": "error", "message": "首帧图像为空"}
            )
            return
        self.reset_session()
        with self.state_lock:
            generation = self.generation + 1
            self.generation = generation
            self.cancel_event = threading.Event()
            self.phase = "first_frame"
            self.total_frames = total_frames
        session_directory = (
            Path(self.settings.session_dir) / uuid.uuid4().hex
        )
        duration_hint = total_frames / max(frames_per_second, 1.0)
        capacity = max(total_frames, int(duration_hint * 30) + 32)
        frame_store = FrameStore(
            session_directory,
            total_frames,
            width,
            height,
            capacity=capacity,
        )
        frame_store.write_frame(0, payload)
        with self.state_lock:
            self.frame_store = frame_store
        await self.outbox.send_text(
            {
                "type": "session_ready",
                "width": width,
                "height": height,
                "total_frames": total_frames,
            }
        )

    async def handle_frame(
        self,
        header: dict[str, Any],
        payload: bytes,
    ) -> None:
        """Store one streamed video frame by its frame index."""
        frame_store = self.frame_store
        if frame_store is None:
            return
        frame_index = int(header.get("index", -1))
        if frame_index <= 0:
            return
        try:
            frame_store.write_frame(frame_index, payload)
        except SessionCancelledError:
            pass
        except Exception:
            logger.exception("failed to store frame %s", frame_index)

    async def handle_start_with_mask(
        self,
        header: dict[str, Any],
        payload: bytes,
    ) -> None:
        """Start inference directly with a confirmed first-frame mask."""
        phase = self.get_phase()
        frame_store = self.frame_store
        if frame_store is None or phase != "first_frame":
            await self.outbox.send_text(
                {
                    "type": "error",
                    "message": "当前会话不能直接使用首帧掩码开始推理",
                }
            )
            return
        base_model_key = header.get("base_model")
        scheme = header.get("scheme")
        if base_model_key not in BASE_MODEL_LABELS:
            await self.outbox.send_text(
                {"type": "error", "message": "不支持的基模"}
            )
            return
        if scheme not in SCHEME_LABELS:
            await self.outbox.send_text(
                {"type": "error", "message": "不支持的优化方案"}
            )
            return
        try:
            mask = decode_mask_png(payload, frame_store.width, frame_store.height)
            labels = (mask > 127).astype("uint8")
            if not bool(labels.any()):
                await self.outbox.send_text(
                    {"type": "error", "message": "首帧掩码不能为空"}
                )
                return
        except Exception as error:
            await self.outbox.send_text(
                {"type": "error", "message": f"掩码解析失败：{error}"}
            )
            return
        with self.state_lock:
            conflict = self.phase != "first_frame"
            if not conflict:
                self.base_model_key = base_model_key
                self.scheme = scheme
                self.phase = "warming"
                generation = self.generation
        if conflict:
            await self.outbox.send_text(
                {
                    "type": "error",
                    "message": "当前会话不能直接使用首帧掩码开始推理",
                }
            )
            return
        self.spawn_worker(
            run_start_with_mask_worker,
            generation,
            frame_store,
            base_model_key,
            scheme,
            labels,
        )

    def handle_start(self, payload: dict[str, Any]) -> None:
        """Validate a start request and spawn first-frame segmentation work."""
        phase = self.get_phase()
        if phase != "first_frame":
            self.outbox.enqueue_text_from_thread(
                {
                    "type": "error",
                    "message": "请先上传视频，或等待当前会话结束后重新开始",
                }
            )
            return
        base_model_key = payload.get("base_model")
        scheme = payload.get("scheme")
        prompt = payload.get("prompt") or {}
        if base_model_key not in BASE_MODEL_LABELS:
            self.outbox.enqueue_text_from_thread(
                {"type": "error", "message": "不支持的基模"}
            )
            return
        if scheme not in SCHEME_LABELS:
            self.outbox.enqueue_text_from_thread(
                {"type": "error", "message": "不支持的优化方案"}
            )
            return
        with self.state_lock:
            frame_store = self.frame_store
            self.base_model_key = base_model_key
            self.scheme = scheme
            self.prompt = prompt
            self.phase = "warming"
            generation = self.generation
        if frame_store is None:
            self.set_phase("failed")
            self.outbox.enqueue_text_from_thread(
                {"type": "error", "message": "首帧尚未准备好"}
            )
            return
        self.spawn_worker(
            run_start_worker,
            generation,
            frame_store,
            base_model_key,
            scheme,
            prompt,
        )

    async def handle_confirm_mask(
        self,
        header: dict[str, Any],
        payload: bytes,
    ) -> None:
        """Confirm an edited first-frame mask and start streaming inference."""
        phase = self.get_phase()
        frame_store = self.frame_store
        if frame_store is None:
            await self.outbox.send_text(
                {"type": "error", "message": "会话不存在"}
            )
            return
        if phase != "awaiting_confirm":
            await self.outbox.send_text(
                {"type": "error", "message": "当前阶段不能确认掩码"}
            )
            return
        try:
            mask = decode_mask_png(payload, frame_store.width, frame_store.height)
            labels = (mask > 127).astype("uint8")
            if not bool(labels.any()):
                await self.outbox.send_text(
                    {"type": "error", "message": "首帧掩码不能为空"}
                )
                return
        except Exception as error:
            await self.outbox.send_text(
                {"type": "error", "message": f"掩码解析失败：{error}"}
            )
            return
        with self.state_lock:
            if self.phase != "awaiting_confirm":
                conflict = True
            else:
                conflict = False
                self.phase = "running"
                generation = self.generation
                base_model_key = self.base_model_key
                scheme = self.scheme
        if conflict:
            await self.outbox.send_text(
                {"type": "error", "message": "当前阶段不能确认掩码"}
            )
            return
        await self.outbox.send_text(
            {
                "type": "status",
                "stage": "inference_started",
                "message": "首帧掩码已确认，开始推理",
            }
        )
        self.spawn_worker(
            run_inference_worker,
            generation,
            frame_store,
            base_model_key,
            scheme,
            labels,
        )
