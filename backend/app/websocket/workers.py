"""Worker thread functions for first-frame segmentation and video inference."""
import base64
import logging
import traceback
from typing import TYPE_CHECKING, Any

import numpy as np

from ..constants import BASE_MODEL_LABELS
from ..first_frame import segment_first_frame
from ..protocol import encode_packet
from ..sam.engine import MemoryPolicyEngine, Sam3NativeEngine
from ..sam.stream import (
    FrameStore,
    SessionCancelledError,
    decode_mask_png,
    encode_mask_png,
)

if TYPE_CHECKING:
    from .session import WebSocketSession

logger = logging.getLogger("vos_demo.websocket.workers")


def run_start_with_mask_worker(
    session: "WebSocketSession",
    generation: int,
    frame_store: FrameStore,
    base_model_key: str,
    scheme: str,
    first_mask: np.ndarray,
) -> None:
    """Warm the selected model and rerun inference from a confirmed mask."""
    inference_started = False
    try:
        label = BASE_MODEL_LABELS[base_model_key]
        session.send_status("warming_model", f"正在预热模型：{label}")
        session.manager.ensure(base_model_key)
        if not session.is_alive(generation):
            return
        session.outbox.enqueue_text_from_thread(
            {
                "type": "warmup_complete",
                "model": base_model_key,
                "label": label,
            }
        )
        session.send_status(
            "inference_started",
            "使用已确认首帧掩码重新推理",
        )
        if session.set_phase_for_generation(generation, "running"):
            inference_started = True
            run_inference_worker(
                session,
                generation,
                frame_store,
                base_model_key,
                scheme,
                first_mask,
            )
    except Exception as error:
        logger.exception("start_with_mask failed")
        if session.is_alive(generation):
            session.send_error(f"重新推理失败：{error}")
            session.set_phase("failed")
    finally:
        if not inference_started and not session.is_alive(generation):
            cleanup_store_quietly(frame_store)


def run_start_worker(
    session: "WebSocketSession",
    generation: int,
    frame_store: FrameStore,
    base_model_key: str,
    scheme: str,
    prompt: dict[str, Any],
) -> None:
    """Warm models, segment the first frame with SAM3 and send its mask."""
    try:
        label = BASE_MODEL_LABELS[base_model_key]
        session.send_status("warming_model", f"正在预热模型：{label}")
        session.manager.ensure(base_model_key)
        if not session.is_alive(generation):
            return
        session.send_status("warming_sam3", "正在预热 SAM3 首帧分割模型…")
        session.manager.ensure("sam3_image")
        if not session.is_alive(generation):
            return
        session.outbox.enqueue_text_from_thread(
            {
                "type": "warmup_complete",
                "model": base_model_key,
                "label": label,
            }
        )
        session.send_status("segmenting", "正在使用 SAM3 分割首帧…")

        prompt_data = build_prompt_payload(
            prompt,
            frame_store.width,
            frame_store.height,
        )
        with session.manager.operation("sam3_image") as bundle:
            first_mask = segment_first_frame(
                bundle,
                frame_store.paths[0],
                prompt_data,
            )
        if not session.is_alive(generation):
            return
        png_bytes = encode_mask_png((first_mask * 255).astype("uint8"))
        session.outbox.enqueue_bytes_from_thread(
            encode_packet(
                {
                    "type": "first_mask",
                    "width": frame_store.width,
                    "height": frame_store.height,
                },
                png_bytes,
            )
        )
        session.send_status(
            "first_mask_ready",
            "首帧分割完成，请修改掩码后确认",
        )
        session.set_phase_for_generation(generation, "awaiting_confirm")
    except Exception as error:
        logger.exception("first-frame segmentation failed")
        if session.is_alive(generation):
            session.send_error(f"首帧分割失败：{error}")
            session.set_phase("failed")


def build_prompt_payload(
    prompt: dict[str, Any],
    width: int,
    height: int,
) -> dict[str, Any]:
    """Decode base64 mask prompt data when present for segmentation."""
    prompt_data = dict(prompt)
    if prompt_data.get("mode") == "mask":
        raw_base64 = prompt_data.pop("mask_png_base64", None)
        if not raw_base64:
            raise ValueError("mask prompt is missing")
        png_bytes = base64.b64decode(raw_base64)
        mask_array = decode_mask_png(png_bytes, width, height)
        prompt_data["mask"] = mask_array
    return prompt_data


def create_inference_engine(
    session: "WebSocketSession",
    base_model_key: str,
    scheme: str,
    frame_store: FrameStore,
    first_mask: np.ndarray,
    bundle: Any,
) -> MemoryPolicyEngine | Sam3NativeEngine:
    """Construct the streaming engine matching model and scheme selection."""
    if base_model_key == "sam3" and scheme == "base":
        return Sam3NativeEngine(bundle.tracker, frame_store, first_mask)
    if base_model_key == "sam3":
        family = "sam3"
        model = bundle.tracker
    else:
        family = "sam2"
        model = bundle
    return MemoryPolicyEngine(
        family=family,
        model=model,
        store=frame_store,
        first_mask=first_mask,
        scheme=scheme,
        base_model=base_model_key,
        rcms_k=session.settings.sam2_rcms_promote,
        rcms_threshold=session.settings.sam2_rcms_quality_threshold,
    )


def run_inference_worker(
    session: "WebSocketSession",
    generation: int,
    frame_store: FrameStore,
    base_model_key: str,
    scheme: str,
    first_mask: np.ndarray,
) -> None:
    """Run streaming frame inference and send masks as each frame completes."""
    engine: MemoryPolicyEngine | Sam3NativeEngine | None = None
    pinned = False
    try:
        bundle = session.manager.pin(base_model_key)
        pinned = True
        engine = create_inference_engine(
            session,
            base_model_key,
            scheme,
            frame_store,
            first_mask,
            bundle,
        )
        with session.manager.lock:
            engine.initialize()
            session.manager.touch(base_model_key)
        if not session.is_alive(generation):
            return
        session.send_status("inferencing", "推理进行中…")

        frame_index = 1
        while True:
            if not frame_store.wait_for_frame_or_end(frame_index):
                break
            if not session.is_alive(generation):
                return
            with session.manager.lock:
                labels = engine.step(frame_index)
                session.manager.touch(base_model_key)
            if not session.is_alive(generation):
                return
            png_bytes = encode_mask_png(labels)
            session.outbox.enqueue_bytes_from_thread(
                encode_packet(
                    {
                        "type": "mask",
                        "frame": frame_index,
                        "width": frame_store.width,
                        "height": frame_store.height,
                    },
                    png_bytes,
                )
            )
            frame_index += 1
        if session.is_alive(generation):
            session.outbox.enqueue_text_from_thread(
                {
                    "type": "done",
                    "total_frames": frame_store.frame_count(),
                }
            )
            session.set_phase("done")
    except SessionCancelledError:
        logger.info("session %s inference cancelled", generation)
    except Exception as error:
        logger.error("inference failed:\n%s", traceback.format_exc())
        if session.is_alive(generation):
            session.send_error(f"推理失败：{error}")
            session.set_phase("failed")
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
        if pinned:
            try:
                session.manager.unpin(base_model_key)
            except Exception:
                pass
        cleanup_store_quietly(frame_store)


def cleanup_store_quietly(frame_store: FrameStore) -> None:
    """Clean up a frame store ignoring cleanup errors."""
    try:
        frame_store.cleanup()
    except Exception:
        pass
