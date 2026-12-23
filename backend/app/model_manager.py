"""Lazy model loading, serialized GPU access and idle memory release."""
from contextlib import contextmanager
import gc
from pathlib import Path
import sys
import threading
import time
from typing import Any, Iterator

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass
import torch

from .config import BACKEND_DIR, Settings

SAM2_MODEL_KEYS = (
    "sam2_tiny",
    "sam2_base",
    "sam2_small",
    "sam2_large",
    "sam2_large_rcms",
)


@dataclass(config=ConfigDict(arbitrary_types_allowed=True))
class Sam3VideoBundle:
    """Loaded SAM3 video model together with its tracker reference."""

    full: Any = Field(description="完整的 SAM3 视频模型对象")
    tracker: Any = Field(description="用于逐帧传播的跟踪器对象")


@dataclass(config=ConfigDict(arbitrary_types_allowed=True))
class Sam3ImageBundle:
    """Loaded SAM3 image model together with its processor."""

    model: Any = Field(description="SAM3 图像模型对象")
    processor: Any = Field(description="SAM3 图像处理器对象")


class ModelEntry:
    """Track one loaded model instance and its usage statistics."""

    def __init__(self, kind: str, value: Any) -> None:
        """Store the model kind, value and initial liveness metadata."""
        self.kind: str = kind
        self.value: Any = value
        self.last_used: float = time.time()
        self.in_use: int = 0


class ModelManager:
    """Manage lazy model loading, GPU serialization and idle unloading."""

    def __init__(self, settings: Settings) -> None:
        """Initialize model storage and start the idle monitor thread."""
        self.settings = settings
        self.lock = threading.RLock()
        self.entries: dict[str, ModelEntry] = {}
        self.pins: dict[str, int] = {}
        self.idle_timeout = max(1, int(settings.idle_timeout_seconds))
        self.stop_event = threading.Event()
        self.prepare_python_paths()
        self.idle_thread = threading.Thread(
            target=self.idle_monitor_loop,
            name="model-idle",
            daemon=True,
        )
        self.idle_thread.start()

    def prepare_python_paths(self) -> None:
        """Add vendored and configured model source directories to sys.path."""
        vendor_directory = str(BACKEND_DIR / "vendor")
        if vendor_directory not in sys.path:
            sys.path.insert(0, vendor_directory)
        if self.settings.sam2_code_dir:
            sam2_path = str(Path(self.settings.sam2_code_dir))
            if sam2_path not in sys.path:
                sys.path.insert(0, sam2_path)
        sam3_code_path = str(Path(self.settings.sam3_code_dir))
        if sam3_code_path not in sys.path:
            sys.path.insert(0, sam3_code_path)

    def validate_model_file(self, path_string: str, environment_name: str) -> None:
        """Ensure a configured model file exists before attempting to load it."""
        if not path_string:
            raise RuntimeError(
                f"model path not configured: set {environment_name} in backend/.env"
            )
        model_path = Path(path_string)
        if not model_path.exists():
            raise RuntimeError(f"model file not found ({environment_name}): {model_path}")

    def resolve_sam2_paths(self, model_key: str) -> tuple[str, str, list[str]]:
        """Return config path, checkpoint path and overrides for a SAM2 key."""
        if model_key == "sam2_tiny":
            config_path = self.settings.sam2_tiny_config
            checkpoint_path = self.settings.sam2_tiny_ckpt
            self.validate_model_file(checkpoint_path, "SAM2_TINY_CKPT")
            return config_path, checkpoint_path, []
        if model_key == "sam2_base":
            config_path = self.settings.sam2_base_config
            checkpoint_path = self.settings.sam2_base_ckpt
            self.validate_model_file(checkpoint_path, "SAM2_BASE_CKPT")
            return config_path, checkpoint_path, []
        if model_key == "sam2_small":
            config_path = self.settings.sam2_small_config
            checkpoint_path = self.settings.sam2_small_ckpt
            self.validate_model_file(checkpoint_path, "SAM2_SMALL_CKPT")
            return config_path, checkpoint_path, []
        if model_key == "sam2_large":
            config_path = self.settings.sam2_large_config
            checkpoint_path = self.settings.sam2_large_ckpt
            self.validate_model_file(checkpoint_path, "SAM2_LARGE_CKPT")
            return config_path, checkpoint_path, []
        if model_key == "sam2_large_rcms":
            config_path = self.settings.sam2_rcms_config
            checkpoint_path = self.settings.sam2_rcms_ckpt
            self.validate_model_file(checkpoint_path, "SAM2_RCMS_CKPT")
            overrides = [
                "++model.sigmoid_scale_for_mem_enc=7.5",
                "++model.sigmoid_bias_for_mem_enc=-4.0",
            ]
            return config_path, checkpoint_path, overrides
        raise ValueError(model_key)

    def load_sam2_model(self, model_key: str) -> Any:
        """Build and prepare a SAM2 video predictor for the given model key."""
        from sam2.build_sam import build_sam2_video_predictor

        config_path, checkpoint_path, overrides = self.resolve_sam2_paths(model_key)
        model = build_sam2_video_predictor(
            config_path,
            checkpoint_path,
            device="cuda",
            hydra_overrides_extra=overrides,
            apply_postprocessing=False,
        )
        model.eval().requires_grad_(False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return model

    def load_sam3_video_model(self) -> Sam3VideoBundle:
        """Build and prepare the SAM3 video model bundle."""
        from sam3.model_builder import build_sam3_video_model

        checkpoint_path = self.settings.sam3_ckpt
        self.validate_model_file(checkpoint_path, "SAM3_CKPT")
        full_model = build_sam3_video_model(
            checkpoint_path=checkpoint_path,
            load_from_HF=False,
            apply_temporal_disambiguation=True,
            strict_state_dict_loading=True,
            device="cuda",
        )
        tracker = full_model.tracker
        tracker.backbone = full_model.detector.backbone
        full_model.eval()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return Sam3VideoBundle(full=full_model, tracker=tracker)

    def load_sam3_image_model(self) -> Sam3ImageBundle:
        """Build and prepare the SAM3 image model bundle used for first frames."""
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        checkpoint_path = self.settings.sam3_ckpt
        self.validate_model_file(checkpoint_path, "SAM3_CKPT")
        model = build_sam3_image_model(
            checkpoint_path=checkpoint_path,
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

    def load_model(self, model_key: str) -> ModelEntry:
        """Load a model by key, store it in the entry table and return the entry."""
        if model_key in SAM2_MODEL_KEYS:
            value = self.load_sam2_model(model_key)
            kind = "sam2"
        elif model_key == "sam3":
            value = self.load_sam3_video_model()
            kind = "sam3_video"
        elif model_key == "sam3_image":
            value = self.load_sam3_image_model()
            kind = "sam3_image"
        else:
            raise ValueError(f"unknown model key: {model_key}")
        entry = ModelEntry(kind, value)
        self.entries[model_key] = entry
        return entry

    def ensure_loaded_locked(self, model_key: str) -> ModelEntry:
        """Return an existing model entry or load it while holding the lock."""
        if model_key in self.entries:
            entry = self.entries[model_key]
            entry.last_used = time.time()
            return entry
        return self.load_model(model_key)

    def ensure(self, model_key: str) -> Any:
        """Ensure a model is loaded and return its model value."""
        with self.lock:
            return self.ensure_loaded_locked(model_key).value

    @contextmanager
    def operation(self, model_key: str) -> Iterator[Any]:
        """Mark a model as temporarily in use during an operation."""
        with self.lock:
            entry = self.ensure_loaded_locked(model_key)
            entry.in_use += 1
            entry.last_used = time.time()
            try:
                yield entry.value
            finally:
                entry.last_used = time.time()
                entry.in_use -= 1

    def pin(self, model_key: str) -> Any:
        """Pin a loaded model so idle cleanup will not unload it."""
        with self.lock:
            entry = self.ensure_loaded_locked(model_key)
            self.pins[model_key] = self.pins.get(model_key, 0) + 1
            entry.last_used = time.time()
            return entry.value

    def unpin(self, model_key: str) -> None:
        """Release one pin from a model and refresh its last-used time."""
        with self.lock:
            self.pins[model_key] = max(0, self.pins.get(model_key, 0) - 1)
            entry = self.entries.get(model_key)
            if entry is not None:
                entry.last_used = time.time()

    def touch(self, model_key: str) -> None:
        """Refresh the last-used timestamp of a loaded model."""
        entry = self.entries.get(model_key)
        if entry is not None:
            entry.last_used = time.time()

    def unload_locked(self, model_key: str) -> None:
        """Drop a model entry and let the CUDA allocator reclaim its memory."""
        entry = self.entries.pop(model_key, None)
        if entry is None:
            return
        entry.value = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def idle_monitor_loop(self) -> None:
        """Periodically unload models that have been idle for too long."""
        while not self.stop_event.wait(2.0):
            self.collect_idle_models()

    def collect_idle_models(self) -> None:
        """Unload all unpinned, idle models whose timeout has elapsed."""
        now = time.time()
        with self.lock:
            for model_key, entry in list(self.entries.items()):
                if self.pins.get(model_key, 0) > 0 or entry.in_use > 0:
                    continue
                if now - entry.last_used >= self.idle_timeout:
                    self.unload_locked(model_key)

    def status(self) -> dict[str, dict[str, Any]]:
        """Return status dictionaries for all currently loaded models."""
        with self.lock:
            return {
                model_key: {
                    "loaded": True,
                    "kind": entry.kind,
                    "pinned": self.pins.get(model_key, 0),
                    "idle_seconds": round(time.time() - entry.last_used, 1),
                }
                for model_key, entry in self.entries.items()
            }

    def shutdown(self) -> None:
        """Stop the idle monitor and unload every loaded model."""
        self.stop_event.set()
        with self.lock:
            for model_key in list(self.entries):
                self.unload_locked(model_key)
