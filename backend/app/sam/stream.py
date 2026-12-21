"""Incremental frame storage and lazy video loaders for live VOS sessions."""
from functools import lru_cache
from pathlib import Path
import threading
import time
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


class SessionCancelled(Exception):
    pass


class FrameStore:
    """Growing frame stream; supports changing sampling rate mid-session."""

    def __init__(self, root, total_frames, width, height, capacity=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.total_frames = int(total_frames)
        self.capacity = max(int(capacity or total_frames), int(total_frames), 1)
        self.width = int(width)
        self.height = int(height)
        self.paths = []
        self.written = []
        self.max_written = -1
        self.cond = threading.Condition()
        self.closed = False
        self.end_requested = False

    def _ensure_index(self, index):
        while len(self.written) <= index:
            i = len(self.written)
            self.paths.append(self.root / f"{i:05d}.jpg")
            self.written.append(False)

    def write_frame(self, index, data):
        index = int(index)
        if index < 0:
            return False
        with self.cond:
            if self.closed:
                raise SessionCancelled()
            self._ensure_index(index)
            if self.written[index]:
                return True
            path = self.paths[index]
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
            self.written[index] = True
            if index > self.max_written:
                self.max_written = index
            self.cond.notify_all()
        return True

    def has_frame(self, index):
        index = int(index)
        with self.cond:
            return 0 <= index < len(self.written) and self.written[index]

    def wait_frame(self, index, timeout=None):
        if index < 0:
            raise IndexError(index)
        deadline = time.monotonic() + timeout if timeout is not None else None
        with self.cond:
            while True:
                if self.closed:
                    raise SessionCancelled()
                if index < len(self.written) and self.written[index]:
                    if self.closed:
                        raise SessionCancelled()
                    return self.paths[index]
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"frame {index} not received")
                    self.cond.wait(min(0.2, max(0.005, remaining)))
                else:
                    self.cond.wait(0.2)

    def wait_for_frame_or_end(self, index):
        with self.cond:
            while True:
                if self.closed:
                    raise SessionCancelled()
                if index < len(self.written) and self.written[index]:
                    return True
                if self.end_requested and index > self.max_written:
                    return False
                self.cond.wait(0.2)

    def mark_end(self):
        with self.cond:
            self.end_requested = True
            self.cond.notify_all()

    def reopen(self):
        with self.cond:
            self.end_requested = False
            self.cond.notify_all()

    def frame_count(self):
        with self.cond:
            return self.max_written + 1

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.notify_all()

    def cleanup(self):
        self.close()
        import shutil
        shutil.rmtree(self.root, ignore_errors=True)


class LazyFrames:
    def __init__(self, store, image_size, loader, mean=None, std=None):
        self.store = store
        self.image_size = image_size
        self.loader = loader
        self.mean = mean
        self.std = std
        self.decode = lru_cache(maxsize=3)(self._decode)

    def _decode(self, index):
        path = self.store.wait_frame(index)
        tensor, _, _ = self.loader(path, self.image_size)
        tensor = tensor.float()
        if self.mean is not None:
            return tensor.sub_(self.mean).div_(self.std)
        return tensor.sub_(0.5).div_(0.5)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        return self.decode(index)

    def __len__(self):
        return self.store.capacity


def init_stream_state_sam2(model, store):
    from sam2.utils.misc import _load_img_as_tensor

    mean = torch.tensor((.485, .456, .406), dtype=torch.float32)[:, None, None]
    std = torch.tensor((.229, .224, .225), dtype=torch.float32)[:, None, None]

    def load(video_path, image_size, offload_video_to_cpu, **kwargs):
        frames = LazyFrames(store, image_size, _load_img_as_tensor, mean, std)
        return frames, store.height, store.width

    with patch("sam2.sam2_video_predictor.load_video_frames", load):
        return model.init_state(
            video_path=str(store.root),
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
        )


def init_stream_state_sam3(tracker, store):
    from sam3.model.utils.sam2_utils import _load_img_as_tensor

    def load(video_path, image_size, offload_video_to_cpu, **kwargs):
        frames = LazyFrames(store, image_size, _load_img_as_tensor)
        return frames, store.height, store.width

    with patch("sam3.model.sam3_tracking_predictor.load_video_frames", load):
        return tracker.init_state(
            video_path=str(store.root),
            offload_video_to_cpu=True,
            offload_state_to_cpu=False,
        )


def features(model, state, t):
    _, _, feats, _, sizes = model._get_image_feature(state, t, 1)
    channels = feats[-1].shape[-1]
    x = feats[-1][:, 0].float().cpu().reshape(*sizes[-1], channels)
    return F.normalize(x, dim=-1)


def decode_frame(model, state, t, history):
    quality = []

    def observe(module, args, outputs):
        scores = outputs[1]
        if scores.shape not in ((1, 1), (1, 3)):
            raise ValueError(f"unexpected decoder quality shape {tuple(scores.shape)}")
        quality.append(scores.detach().float().cpu().flatten().expand(3).clone())

    handle = model.sam_mask_decoder.register_forward_hook(observe)
    try:
        out, logits = model._run_single_frame_inference(
            inference_state=state,
            output_dict=history,
            frame_idx=t,
            batch_size=1,
            is_init_cond_frame=False,
            point_inputs=None,
            mask_inputs=None,
            reverse=False,
            run_mem_encoder=True,
        )
    finally:
        handle.remove()
    if len(quality) != 1:
        raise RuntimeError("unexpected decoder calls")
    return out, logits, quality[0]


def indexed_result(logits, ids):
    best, winner = logits[:, 0].max(dim=0)
    lut = torch.as_tensor(ids, dtype=torch.uint8, device=winner.device)
    return torch.where(best > 0., lut[winner], 0).cpu().numpy()


def encode_mask_png(labels):
    import io
    labels = np.asarray(labels)
    if labels.dtype != np.uint8:
        labels = labels.astype(np.uint8)
    image = Image.fromarray(labels, mode="L")
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def decode_mask_png(data, width=None, height=None):
    import io
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert("L")
        if width is not None and height is not None and image.size != (width, height):
            image = image.resize((width, height), Image.NEAREST)
        return np.asarray(image)
