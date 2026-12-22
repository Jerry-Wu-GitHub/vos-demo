"""WebSocket session: live frame upload, SAM3 first-frame prompt and streaming inference."""
import asyncio
import base64
import json
import logging
import threading
import traceback
import uuid
from pathlib import Path

from fastapi import WebSocket, WebSocketDisconnect

from .constants import BASE_MODEL_LABELS, SCHEME_LABELS
from .first_frame import segment_first_frame
from .model_manager import ModelManager
from .protocol import decode_packet, encode_packet
from .sam.engine import MemoryPolicyEngine, Sam3NativeEngine
from .sam.stream import (
    FrameStore,
    SessionCancelled,
    decode_mask_png,
    encode_mask_png,
)
from .config import Settings

logger = logging.getLogger("vos_demo.ws")


class Outbox:
    def __init__(self, ws: WebSocket, loop: asyncio.AbstractEventLoop):
        self.ws = ws
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue()
        self.closed = False

    def send_text_threadsafe(self, obj: dict):
        if self.closed:
            return
        text = json.dumps(obj, ensure_ascii=False)
        self.loop.call_soon_threadsafe(self.queue.put_nowait, text)

    def send_bytes_threadsafe(self, data: bytes):
        if self.closed:
            return
        self.loop.call_soon_threadsafe(self.queue.put_nowait, data)

    async def send_text(self, obj: dict):
        await self.queue.put(json.dumps(obj, ensure_ascii=False))

    async def send_bytes(self, data: bytes):
        await self.queue.put(data)

    async def sender_loop(self):
        while True:
            item = await self.queue.get()
            if item is None:
                return
            try:
                if isinstance(item, (bytes, bytearray)):
                    await self.ws.send_bytes(bytes(item))
                else:
                    await self.ws.send_text(item)
            except Exception:
                self.closed = True
                return

    def close(self):
        self.closed = True
        try:
            self.loop.call_soon_threadsafe(self.queue.put_nowait, None)
        except Exception:
            pass


class ClientSession:
    def __init__(self, ws: WebSocket, manager: ModelManager, settings: Settings):
        self.ws = ws
        self.manager = manager
        self.settings = settings
        self.loop = asyncio.get_running_loop()
        self.outbox = Outbox(ws, self.loop)
        self.state_lock = threading.Lock()
        self.gen = 0
        self.cancel = threading.Event()
        self.store = None
        self.base_key = None
        self.scheme = None
        self.prompt = None
        self.phase = "idle"
        self.worker = None
        self.total_frames = 0

    # ----- state helpers -----
    def _alive(self, gen):
        return self.gen == gen and not self.cancel.is_set()

    def _set_phase(self, phase):
        with self.state_lock:
            self.phase = phase

    def _get_phase(self):
        with self.state_lock:
            return self.phase

    def _send_status(self, stage, message, **extra):
        msg = {"type": "status", "stage": stage, "message": message}
        msg.update(extra)
        self.outbox.send_text_threadsafe(msg)

    def _send_error(self, message):
        self.outbox.send_text_threadsafe({"type": "error", "message": str(message)})

    def _spawn(self, fn, *args):
        t = threading.Thread(target=self._run_thread, args=(fn, args), daemon=True)
        with self.state_lock:
            self.worker = t
        t.start()

    def _run_thread(self, fn, args):
        try:
            fn(*args)
        except Exception:
            logger.exception("session worker crashed")
            if self._alive(args[0]):
                self._send_error("后端处理失败")
                self._set_phase("failed")

    def reset_session(self):
        with self.state_lock:
            self.gen += 1
            self.cancel.set()
            old_store = self.store
            self.store = None
            self.phase = "idle"
            self.base_key = None
            self.scheme = None
            self.prompt = None
            self.total_frames = 0
            self.cancel = threading.Event()
        if old_store is not None:
            old_worker = self.worker
            if old_worker is not None and old_worker.is_alive():
                old_store.close()
            else:
                old_store.cleanup()
        with self.state_lock:
            self.worker = None

    async def run(self):
        await self.ws.accept()
        sender_task = asyncio.create_task(self.outbox.sender_loop())
        try:
            while True:
                message = await self.ws.receive()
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
            self._shutdown()
            self.outbox.close()
            try:
                await asyncio.wait_for(sender_task, timeout=2.0)
            except Exception:
                sender_task.cancel()

    def _shutdown(self):
        with self.state_lock:
            self.gen += 1
            self.cancel.set()
            store = self.store
            worker = self.worker
            self.store = None
            self.phase = "idle"
        if store is not None:
            if worker is not None and worker.is_alive():
                store.close()
            else:
                store.cleanup()

    async def handle_text(self, payload):
        msg_type = payload.get("type")
        if msg_type == "ping":
            await self.outbox.send_text({"type": "pong"})
        elif msg_type == "start":
            self.handle_start(payload)
        elif msg_type == "end_stream":
            store = self.store
            if store is not None:
                store.mark_end()
        elif msg_type == "reopen_stream":
            store = self.store
            if store is not None:
                store.reopen()
        elif msg_type == "reset":
            self.reset_session()
            await self.outbox.send_text({"type": "status", "stage": "reset", "message": "会话已重置"})
        else:
            await self.outbox.send_text({"type": "error", "message": f"unknown message: {msg_type}"})

    async def handle_binary(self, data):
        try:
            header, payload = decode_packet(data)
        except Exception as exc:
            await self.outbox.send_text({"type": "error", "message": f"invalid packet: {exc}"})
            return
        msg_type = header.get("type")
        if msg_type == "first_frame":
            await self.handle_first_frame(header, payload)
        elif msg_type == "frame":
            await self.handle_frame(header, payload)
        elif msg_type == "confirm_mask":
            await self.handle_confirm_mask(header, payload)
        elif msg_type == "start_with_mask":
            await self.handle_start_with_mask(header, payload)
        else:
            await self.outbox.send_text({"type": "error", "message": f"unknown binary message: {msg_type}"})

    async def handle_first_frame(self, header, payload):
        width = int(header.get("width") or 0)
        height = int(header.get("height") or 0)
        total_frames = int(header.get("total_frames") or 0)
        try:
            fps = float(header.get("fps") or 10)
        except (TypeError, ValueError):
            fps = 10.0
        if width <= 0 or height <= 0 or total_frames <= 0:
            await self.outbox.send_text({"type": "error", "message": "首帧元数据无效"})
            return
        if not payload:
            await self.outbox.send_text({"type": "error", "message": "首帧图像为空"})
            return
        self.reset_session()
        with self.state_lock:
            gen = self.gen + 1
            self.gen = gen
            self.cancel = threading.Event()
            self.phase = "first_frame"
            self.total_frames = total_frames
        session_dir = Path(self.settings.session_dir) / uuid.uuid4().hex
        duration_hint = total_frames / max(fps, 1.0)
        capacity = max(total_frames, int(duration_hint * 30) + 32)
        store = FrameStore(session_dir, total_frames, width, height, capacity=capacity)
        store.write_frame(0, payload)
        with self.state_lock:
            self.store = store
        await self.outbox.send_text({
            "type": "session_ready",
            "width": width,
            "height": height,
            "total_frames": total_frames,
        })

    async def handle_frame(self, header, payload):
        store = self.store
        if store is None:
            return
        index = int(header.get("index", -1))
        if index <= 0:
            return
        try:
            store.write_frame(index, payload)
        except SessionCancelled:
            pass
        except Exception:
            logger.exception("failed to store frame %s", index)

    async def handle_start_with_mask(self, header, payload):
        phase = self._get_phase()
        store = self.store
        if store is None or phase != "first_frame":
            await self.outbox.send_text({"type": "error", "message": "当前会话不能直接使用首帧掩码开始推理"})
            return
        base_key = header.get("base_model")
        scheme = header.get("scheme")
        if base_key not in BASE_MODEL_LABELS:
            await self.outbox.send_text({"type": "error", "message": "不支持的基模"})
            return
        if scheme not in SCHEME_LABELS:
            await self.outbox.send_text({"type": "error", "message": "不支持的优化方案"})
            return
        try:
            mask = decode_mask_png(payload, store.width, store.height)
            labels = (mask > 127).astype("uint8")
            if not bool(labels.any()):
                await self.outbox.send_text({"type": "error", "message": "首帧掩码不能为空"})
                return
        except Exception as exc:
            await self.outbox.send_text({"type": "error", "message": f"掩码解析失败：{exc}"})
            return
        with self.state_lock:
            conflict = self.phase != "first_frame"
            if not conflict:
                self.base_key = base_key
                self.scheme = scheme
                self.phase = "warming"
                gen = self.gen
        if conflict:
            await self.outbox.send_text({"type": "error", "message": "当前会话不能直接使用首帧掩码开始推理"})
            return
        self._spawn(self._worker_start_with_mask, gen, store, base_key, scheme, labels)

    def _worker_start_with_mask(self, gen, store, base_key, scheme, first_mask):
        inference_started = False
        try:
            label = BASE_MODEL_LABELS[base_key]
            self._send_status("warming_model", f"正在预热模型：{label}")
            self.manager.ensure(base_key)
            if not self._alive(gen):
                return
            self.outbox.send_text_threadsafe({
                "type": "warmup_complete",
                "model": base_key,
                "label": label,
            })
            self._send_status("inference_started", "使用已确认首帧掩码重新推理")
            with self.state_lock:
                if self.gen == gen:
                    self.phase = "running"
            inference_started = True
            self._worker_inference(gen, store, base_key, scheme, first_mask)
        except Exception as exc:
            logger.exception("start_with_mask failed")
            if self._alive(gen):
                self._send_error(f"重新推理失败：{exc}")
                self._set_phase("failed")
            if not inference_started:
                try:
                    store.cleanup()
                except Exception:
                    pass
        finally:
            if not inference_started and not self._alive(gen):
                try:
                    store.cleanup()
                except Exception:
                    pass

    def handle_start(self, payload):
        phase = self._get_phase()
        if phase != "first_frame":
            self.outbox.send_text_threadsafe({
                "type": "error",
                "message": "请先上传视频，或等待当前会话结束后重新开始",
            })
            return
        base_key = payload.get("base_model")
        scheme = payload.get("scheme")
        prompt = payload.get("prompt") or {}
        if base_key not in BASE_MODEL_LABELS:
            self.outbox.send_text_threadsafe({"type": "error", "message": "不支持的基模"})
            return
        if scheme not in SCHEME_LABELS:
            self.outbox.send_text_threadsafe({"type": "error", "message": "不支持的优化方案"})
            return
        with self.state_lock:
            store = self.store
            self.base_key = base_key
            self.scheme = scheme
            self.prompt = prompt
            self.phase = "warming"
            gen = self.gen
        if store is None:
            self._set_phase("failed")
            self.outbox.send_text_threadsafe({"type": "error", "message": "首帧尚未准备好"})
            return
        self._spawn(self._worker_start, gen, store, base_key, scheme, prompt)

    def _worker_start(self, gen, store, base_key, scheme, prompt):
        try:
            label = BASE_MODEL_LABELS[base_key]
            self._send_status("warming_model", f"正在预热模型：{label}")
            self.manager.ensure(base_key)
            if not self._alive(gen):
                return
            self._send_status("warming_sam3", "正在预热 SAM3 首帧分割模型…")
            self.manager.ensure("sam3_image")
            if not self._alive(gen):
                return
            self.outbox.send_text_threadsafe({
                "type": "warmup_complete",
                "model": base_key,
                "label": label,
            })
            self._send_status("segmenting", "正在使用 SAM3 分割首帧…")

            prompt_data = dict(prompt)
            if prompt_data.get("mode") == "mask":
                raw_b64 = prompt_data.pop("mask_png_base64", None)
                if not raw_b64:
                    raise ValueError("mask prompt is missing")
                png = base64.b64decode(raw_b64)
                mask_arr = decode_mask_png(png, store.width, store.height)
                prompt_data["mask"] = mask_arr

            with self.manager.operation("sam3_image") as bundle:
                mask = segment_first_frame(bundle, store.paths[0], prompt_data)
            if not self._alive(gen):
                return
            png_out = encode_mask_png((mask * 255).astype("uint8"))
            self.outbox.send_bytes_threadsafe(encode_packet({
                "type": "first_mask",
                "width": store.width,
                "height": store.height,
            }, png_out))
            self._send_status("first_mask_ready", "首帧分割完成，请修改掩码后确认")
            with self.state_lock:
                if self.gen == gen:
                    self.phase = "awaiting_confirm"
        except Exception as exc:
            logger.exception("first-frame segmentation failed")
            if self._alive(gen):
                self._send_error(f"首帧分割失败：{exc}")
                self._set_phase("failed")

    async def handle_confirm_mask(self, header, payload):
        phase = self._get_phase()
        store = self.store
        if store is None:
            await self.outbox.send_text({"type": "error", "message": "会话不存在"})
            return
        if phase != "awaiting_confirm":
            await self.outbox.send_text({"type": "error", "message": "当前阶段不能确认掩码"})
            return
        try:
            mask = decode_mask_png(payload, store.width, store.height)
            labels = (mask > 127).astype("uint8")
            if not bool(labels.any()):
                await self.outbox.send_text({"type": "error", "message": "首帧掩码不能为空"})
                return
        except Exception as exc:
            await self.outbox.send_text({"type": "error", "message": f"掩码解析失败：{exc}"})
            return
        with self.state_lock:
            if self.phase != "awaiting_confirm":
                conflict = True
            else:
                conflict = False
                self.phase = "running"
                gen = self.gen
                base_key = self.base_key
                scheme = self.scheme
        if conflict:
            await self.outbox.send_text({"type": "error", "message": "当前阶段不能确认掩码"})
            return
        await self.outbox.send_text({
            "type": "status",
            "stage": "inference_started",
            "message": "首帧掩码已确认，开始推理",
        })
        self._spawn(
            self._worker_inference,
            gen,
            store,
            base_key,
            scheme,
            labels,
        )

    def _worker_inference(self, gen, store, base_key, scheme, first_mask):
        engine = None
        pinned = False
        try:
            bundle = self.manager.pin(base_key)
            pinned = True
            if base_key == "sam3" and scheme == "base":
                engine = Sam3NativeEngine(bundle.tracker, store, first_mask)
            else:
                if base_key == "sam3":
                    family = "sam3"
                    model = bundle.tracker
                else:
                    family = "sam2"
                    model = bundle
                engine = MemoryPolicyEngine(
                    family=family,
                    model=model,
                    store=store,
                    first_mask=first_mask,
                    scheme=scheme,
                    base_model=base_key,
                    rcms_k=self.settings.sam2_rcms_promote,
                    rcms_threshold=self.settings.sam2_rcms_quality_threshold,
                )
            with self.manager.lock:
                engine.initialize()
                self.manager.touch(base_key)
            if not self._alive(gen):
                return
            self._send_status("inferencing", "推理进行中…")

            t = 1
            while True:
                if not store.wait_for_frame_or_end(t):
                    break
                if not self._alive(gen):
                    return
                with self.manager.lock:
                    labels = engine.step(t)
                    self.manager.touch(base_key)
                if not self._alive(gen):
                    return
                png_out = encode_mask_png(labels)
                self.outbox.send_bytes_threadsafe(encode_packet({
                    "type": "mask",
                    "frame": t,
                    "width": store.width,
                    "height": store.height,
                }, png_out))
                t += 1
            if self._alive(gen):
                self.outbox.send_text_threadsafe({
                    "type": "done",
                    "total_frames": store.frame_count(),
                })
                self._set_phase("done")
        except SessionCancelled:
            logger.info("session %s inference cancelled", gen)
        except Exception as exc:
            logger.error("inference failed:\n%s", traceback.format_exc())
            if self._alive(gen):
                self._send_error(f"推理失败：{exc}")
                self._set_phase("failed")
        finally:
            if engine is not None:
                try:
                    engine.close()
                except Exception:
                    pass
            if pinned:
                try:
                    self.manager.unpin(base_key)
                except Exception:
                    pass
            try:
                store.cleanup()
            except Exception:
                pass


async def serve_websocket(ws: WebSocket, manager: ModelManager, settings: Settings):
    session = ClientSession(ws, manager, settings)
    await session.run()
