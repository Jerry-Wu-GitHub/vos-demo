"""Lazy model loading, serialized GPU access and idle memory release."""
from contextlib import contextmanager
from dataclasses import dataclass
import gc
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict

import torch

from .config import Settings, BACKEND_DIR


@dataclass
class Sam3VideoBundle:
    full: Any
    tracker: Any


@dataclass
class Sam3ImageBundle:
    model: Any
    processor: Any


class ModelEntry:
    def __init__(self, kind: str, value: Any):
        self.kind = kind
        self.value = value
        self.last_used = time.time()
        self.in_use = 0


class ModelManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.RLock()
        self.entries: Dict[str, ModelEntry] = {}
        self.pins: Dict[str, int] = {}
        self.idle_timeout = max(1, int(settings.idle_timeout_seconds))
        self._stop = threading.Event()
        self._prepare_paths()
        self._idle_thread = threading.Thread(target=self._idle_loop, name="model-idle", daemon=True)
        self._idle_thread.start()

    def _prepare_paths(self):
        vendor = str(BACKEND_DIR / "vendor")
        if vendor not in sys.path:
            sys.path.insert(0, vendor)
        if self.settings.sam2_code_dir:
            p = str(Path(self.settings.sam2_code_dir))
            if p not in sys.path:
                sys.path.insert(0, p)
        sam3_code = str(Path(self.settings.sam3_code_dir))
        if sam3_code not in sys.path:
            sys.path.insert(0, sam3_code)

    def _check_file(self, path_str: str, env_name: str):
        if not path_str:
            raise RuntimeError(f"model path not configured: set {env_name} in backend/.env")
        path = Path(path_str)
        if not path.exists():
            raise RuntimeError(f"model file not found ({env_name}): {path}")

    def _load_sam2(self, key: str):
        from sam2.build_sam import build_sam2_video_predictor

        overrides = []
        if key == "sam2_tiny":
            cfg = self.settings.sam2_tiny_config
            ckpt = self.settings.sam2_tiny_ckpt
            self._check_file(ckpt, "SAM2_TINY_CKPT")
        elif key == "sam2_base":
            cfg = self.settings.sam2_base_config
            ckpt = self.settings.sam2_base_ckpt
            self._check_file(ckpt, "SAM2_BASE_CKPT")
        elif key == "sam2_small":
            cfg = self.settings.sam2_small_config
            ckpt = self.settings.sam2_small_ckpt
            self._check_file(ckpt, "SAM2_SMALL_CKPT")
        elif key == "sam2_large":
            cfg = self.settings.sam2_large_config
            ckpt = self.settings.sam2_large_ckpt
            self._check_file(ckpt, "SAM2_LARGE_CKPT")
        elif key == "sam2_large_rcms":
            cfg = self.settings.sam2_rcms_config
            ckpt = self.settings.sam2_rcms_ckpt
            self._check_file(ckpt, "SAM2_RCMS_CKPT")
            overrides = [
                "++model.sigmoid_scale_for_mem_enc=7.5",
                "++model.sigmoid_bias_for_mem_enc=-4.0",
            ]
        else:
            raise ValueError(key)

        model = build_sam2_video_predictor(
            cfg,
            ckpt,
            device="cuda",
            hydra_overrides_extra=overrides,
            apply_postprocessing=False,
        )
        model.eval().requires_grad_(False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return model

    def _load_sam3_video(self):
        from sam3.model_builder import build_sam3_video_model

        ckpt = self.settings.sam3_ckpt
        self._check_file(ckpt, "SAM3_CKPT")
        full = build_sam3_video_model(
            checkpoint_path=ckpt,
            load_from_HF=False,
            apply_temporal_disambiguation=True,
            strict_state_dict_loading=True,
            device="cuda",
        )
        tracker = full.tracker
        tracker.backbone = full.detector.backbone
        full.eval()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return Sam3VideoBundle(full=full, tracker=tracker)

    def _load_sam3_image(self):
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        ckpt = self.settings.sam3_ckpt
        self._check_file(ckpt, "SAM3_CKPT")
        model = build_sam3_image_model(
            checkpoint_path=ckpt,
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=True,
            device="cuda",
            eval_mode=True,
        )
        processor = Sam3Processor(model, device="cuda")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return Sam3ImageBundle(model=model, processor=processor)

    def _load(self, key: str):
        t0 = time.time()
        if key in ("sam2_tiny", "sam2_base", "sam2_small", "sam2_large", "sam2_large_rcms"):
            value = self._load_sam2(key)
            kind = "sam2"
        elif key == "sam3":
            value = self._load_sam3_video()
            kind = "sam3_video"
        elif key == "sam3_image":
            value = self._load_sam3_image()
            kind = "sam3_image"
        else:
            raise ValueError(f"unknown model key: {key}")
        entry = ModelEntry(kind, value)
        self.entries[key] = entry
        return entry

    def _ensure_loaded_locked(self, key: str) -> ModelEntry:
        if key in self.entries:
            entry = self.entries[key]
            entry.last_used = time.time()
            return entry
        entry = self._load(key)
        return entry

    def ensure(self, key: str) -> Any:
        with self.lock:
            return self._ensure_loaded_locked(key).value

    @contextmanager
    def operation(self, key: str):
        with self.lock:
            entry = self._ensure_loaded_locked(key)
            entry.in_use += 1
            entry.last_used = time.time()
            try:
                yield entry.value
            finally:
                entry.last_used = time.time()
                entry.in_use -= 1

    def pin(self, key: str) -> Any:
        with self.lock:
            entry = self._ensure_loaded_locked(key)
            self.pins[key] = self.pins.get(key, 0) + 1
            entry.last_used = time.time()
            return entry.value

    def unpin(self, key: str):
        with self.lock:
            self.pins[key] = max(0, self.pins.get(key, 0) - 1)
            entry = self.entries.get(key)
            if entry is not None:
                entry.last_used = time.time()

    def touch(self, key: str):
        entry = self.entries.get(key)
        if entry is not None:
            entry.last_used = time.time()

    def _unload_locked(self, key: str):
        entry = self.entries.pop(key, None)
        if entry is None:
            return
        # Drop references held by entry and allow CUDA allocator to reclaim memory.
        entry.value = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _idle_loop(self):
        while not self._stop.wait(2.0):
            self.collect_idle()

    def collect_idle(self):
        now = time.time()
        with self.lock:
            for key, entry in list(self.entries.items()):
                if self.pins.get(key, 0) > 0 or entry.in_use > 0:
                    continue
                if now - entry.last_used >= self.idle_timeout:
                    self._unload_locked(key)

    def status(self):
        with self.lock:
            return {
                key: {
                    "loaded": True,
                    "kind": entry.kind,
                    "pinned": self.pins.get(key, 0),
                    "idle_seconds": round(time.time() - entry.last_used, 1),
                }
                for key, entry in self.entries.items()
            }

    def shutdown(self):
        self._stop.set()
        with self.lock:
            for key in list(self.entries):
                self._unload_locked(key)
