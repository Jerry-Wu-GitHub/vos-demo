"""Incremental frame storage and lazy video loaders for live VOS sessions."""
from functools import lru_cache, partial
import io
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Callable, Optional
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


class SessionCancelledError(Exception):
    """Raised when a frame stream session has been closed or cancelled."""


class FrameStore:
    """Growing frame stream that supports changing sampling rate mid-session."""

    def __init__(
        self,
        root: Path | str,
        total_frames: int,
        width: int,
        height: int,
        capacity: Optional[int] = None,
    ) -> None:
        """Create the session directory and initialize frame bookkeeping."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.total_frames = int(total_frames)
        self.capacity = max(
            int(capacity or total_frames),
            int(total_frames),
            1,
        )
        self.width = int(width)
        self.height = int(height)
        self.paths: list[Path] = []
        self.written: list[bool] = []
        self.max_written = -1
        self.condition = threading.Condition()
        self.closed = False
        self.end_requested = False

    def ensure_index(self, index: int) -> None:
        """Extend per-frame path and written-flag arrays up to the given index."""
        while len(self.written) <= index:
            frame_index = len(self.written)
            self.paths.append(self.root / f"{frame_index:05d}.jpg")
            self.written.append(False)

    def write_frame(self, index: int, data: bytes) -> bool:
        """Atomically write one frame image to disk if not already present."""
        frame_index = int(index)
        if frame_index < 0:
            return False
        with self.condition:
            if self.closed:
                raise SessionCancelledError()
            self.ensure_index(frame_index)
            if self.written[frame_index]:
                return True
            frame_path = self.paths[frame_index]
            temporary_path = frame_path.with_suffix(".tmp")
            temporary_path.write_bytes(data)
            temporary_path.replace(frame_path)
            self.written[frame_index] = True
            if frame_index > self.max_written:
                self.max_written = frame_index
            self.condition.notify_all()
        return True

    def has_frame(self, index: int) -> bool:
        """Return whether the frame at the given index has been written."""
        frame_index = int(index)
        with self.condition:
            return (
                0 <= frame_index < len(self.written)
                and self.written[frame_index]
            )

    def wait_frame(
        self,
        index: int,
        timeout: Optional[float] = None,
    ) -> Path:
        """Block until a frame is written and return its path."""
        if index < 0:
            raise IndexError(index)
        deadline = (
            time.monotonic() + timeout if timeout is not None else None
        )
        with self.condition:
            while True:
                if self.closed:
                    raise SessionCancelledError()
                if index < len(self.written) and self.written[index]:
                    return self.paths[index]
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"frame {index} not received")
                    self.condition.wait(min(0.2, max(0.005, remaining)))
                else:
                    self.condition.wait(0.2)

    def wait_for_frame_or_end(self, index: int) -> bool:
        """Wait for a frame or return False once stream end passed it."""
        with self.condition:
            while True:
                if self.closed:
                    raise SessionCancelledError()
                if index < len(self.written) and self.written[index]:
                    return True
                if self.end_requested and index > self.max_written:
                    return False
                self.condition.wait(0.2)

    def mark_end(self) -> None:
        """Mark that no more frames will be sent for this stream period."""
        with self.condition:
            self.end_requested = True
            self.condition.notify_all()

    def reopen(self) -> None:
        """Allow more frames to be streamed after a previous end mark."""
        with self.condition:
            self.end_requested = False
            self.condition.notify_all()

    def frame_count(self) -> int:
        """Return the number of frames available up to the highest written."""
        with self.condition:
            return self.max_written + 1

    def close(self) -> None:
        """Mark the store closed and wake all waiting threads."""
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def cleanup(self) -> None:
        """Close the store and remove its session directory."""
        self.close()
        shutil.rmtree(self.root, ignore_errors=True)


class LazyFrameSequence:
    """Sequence-like lazy frame loader backed by a FrameStore."""

    def __init__(
        self,
        store: FrameStore,
        image_size: int,
        loader: Callable[..., tuple[torch.Tensor, Any, Any]],
        mean: Optional[torch.Tensor] = None,
        std: Optional[torch.Tensor] = None,
    ) -> None:
        """Store frame source, image size and normalization statistics."""
        self.store = store
        self.image_size = image_size
        self.loader = loader
        self.mean = mean
        self.std = std

    @lru_cache(maxsize=3)
    def decode(self, index: int) -> torch.Tensor:
        """Load, normalize and cache one frame tensor."""
        frame_path = self.store.wait_frame(index)
        tensor, _, _ = self.loader(frame_path, self.image_size)
        tensor = tensor.float()
        if self.mean is not None:
            return tensor.sub_(self.mean).div_(self.std)
        return tensor.sub_(0.5).div_(0.5)

    def __getitem__(self, index: int) -> torch.Tensor:
        """Return a normalized frame tensor by index."""
        if index < 0:
            index += len(self)
        return self.decode(index)

    def __len__(self) -> int:
        """Return the maximum number of frames this sequence may store."""
        return self.store.capacity


def load_sam2_frames_from_store(
    store: FrameStore,
    video_path: str,
    image_size: int,
    offload_video_to_cpu: bool,
    **kwargs: Any,
) -> tuple[LazyFrameSequence, int, int]:
    """Load SAM2 frames lazily from a live frame store."""
    from sam2.utils.misc import _load_img_as_tensor

    mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
    std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]
    frames = LazyFrameSequence(store, image_size, _load_img_as_tensor, mean, std)
    return frames, store.height, store.width


def load_sam3_frames_from_store(
    store: FrameStore,
    video_path: str,
    image_size: int,
    offload_video_to_cpu: bool,
    **kwargs: Any,
) -> tuple[LazyFrameSequence, int, int]:
    """Load SAM3 frames lazily from a live frame store."""
    from sam3.model.utils.sam2_utils import _load_img_as_tensor

    frames = LazyFrameSequence(store, image_size, _load_img_as_tensor)
    return frames, store.height, store.width


def init_stream_state_sam2(model: Any, store: FrameStore) -> dict[str, Any]:
    """Initialize a SAM2 video tracking state backed by live frames."""
    loader = partial(load_sam2_frames_from_store, store)
    with patch("sam2.sam2_video_predictor.load_video_frames", loader):
        return model.init_state(
            video_path=str(store.root),
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
        )


def init_stream_state_sam3(tracker: Any, store: FrameStore) -> dict[str, Any]:
    """Initialize a SAM3 tracker state backed by live frames."""
    loader = partial(load_sam3_frames_from_store, store)
    with patch("sam3.model.sam3_tracking_predictor.load_video_frames", loader):
        return tracker.init_state(
            video_path=str(store.root),
            offload_video_to_cpu=True,
            offload_state_to_cpu=False,
        )


def extract_frame_features(
    model: Any,
    state: dict[str, Any],
    frame_index: int,
) -> torch.Tensor:
    """Extract normalized pre-memory features on CPU for a frame."""
    _, _, feature_maps, _, sizes = model._get_image_feature(
        state,
        frame_index,
        1,
    )
    channels = feature_maps[-1].shape[-1]
    features = feature_maps[-1][:, 0].float().cpu().reshape(
        *sizes[-1],
        channels,
    )
    return F.normalize(features, dim=-1)


class DecoderQualityRecorder:
    """Forward hook that records decoder quality score tensors."""

    def __init__(self) -> None:
        """Initialize an empty quality list."""
        self.quality_items: list[torch.Tensor] = []

    def __call__(
        self,
        module: Any,
        args: Any,
        outputs: Any,
    ) -> None:
        """Validate and append decoder quality outputs."""
        scores = outputs[1]
        if scores.shape not in ((1, 1), (1, 3)):
            raise ValueError(
                f"unexpected decoder quality shape {tuple(scores.shape)}"
            )
        self.quality_items.append(
            scores.detach().float().cpu().flatten().expand(3).clone()
        )


def decode_frame(
    model: Any,
    state: dict[str, Any],
    frame_index: int,
    memory_history: dict[str, dict[int, Any]],
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    """Run one single-frame inference step and capture decoder quality."""
    recorder = DecoderQualityRecorder()
    handle = model.sam_mask_decoder.register_forward_hook(recorder)
    try:
        output, logits = model._run_single_frame_inference(
            inference_state=state,
            output_dict=memory_history,
            frame_idx=frame_index,
            batch_size=1,
            is_init_cond_frame=False,
            point_inputs=None,
            mask_inputs=None,
            reverse=False,
            run_mem_encoder=True,
        )
    finally:
        handle.remove()
    if len(recorder.quality_items) != 1:
        raise RuntimeError("unexpected decoder calls")
    return output, logits, recorder.quality_items[0]


def build_indexed_mask(
    logits: torch.Tensor,
    object_ids: list[int],
) -> np.ndarray:
    """Convert per-object logits into an indexed label mask."""
    best_scores, winning_indices = logits[:, 0].max(dim=0)
    lookup_table = torch.as_tensor(
        object_ids,
        dtype=torch.uint8,
        device=winning_indices.device,
    )
    return torch.where(
        best_scores > 0.0,
        lookup_table[winning_indices],
        0,
    ).cpu().numpy()


def encode_mask_png(labels: np.ndarray) -> bytes:
    """Encode an indexed mask as a grayscale PNG."""
    label_array = np.asarray(labels)
    if label_array.dtype != np.uint8:
        label_array = label_array.astype(np.uint8)
    image = Image.fromarray(label_array, mode="L")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def decode_mask_png(
    data: bytes,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> np.ndarray:
    """Decode a grayscale PNG mask and optionally resize to target dimensions."""
    with Image.open(io.BytesIO(data)) as image:
        grayscale_image = image.convert("L")
        if (
            width is not None
            and height is not None
            and grayscale_image.size != (width, height)
        ):
            grayscale_image = grayscale_image.resize(
                (width, height),
                Image.NEAREST,
            )
        return np.asarray(grayscale_image)
