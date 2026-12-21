"""Streaming VOS engines for the four base models and five memory schemes."""
from contextlib import nullcontext
import gc

import numpy as np
import torch

from .memory import LayerAppearanceBank, Layers
from .signals import describe
from .bank import Bank
from .stream import (
    decode_frame,
    features,
    indexed_result,
    init_stream_state_sam2,
    init_stream_state_sam3,
)


def _amp():
    if torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


SAM3_NATIVE_FLAGS = {
    "use_memory_selection": True,
    "max_cond_frames_in_attn": 4,
    "keep_first_cond_frame": False,
    "non_overlap_masks_for_output": False,
    "trim_past_non_cond_mem_for_eval": False,
}
SAM3_CUSTOM_FLAGS = {
    "use_memory_selection": False,
    "max_cond_frames_in_attn": -1,
    "keep_first_cond_frame": True,
    "non_overlap_masks_for_output": False,
    "trim_past_non_cond_mem_for_eval": False,
}


def apply_flags(tracker, flags):
    for key, value in flags.items():
        setattr(tracker, key, value)


class MemoryPolicyEngine:
    """SAM2.1 (Small/Large/RCMS) and SAM3 tracker with our memory policies."""

    def __init__(self, family, model, store, first_mask, scheme, base_model,
                 rcms_k=4, rcms_threshold=0.6):
        self.family = family
        self.model = model
        self.store = store
        self.scheme = scheme
        self.base_model = base_model
        self.rcms_k = rcms_k
        self.rcms_threshold = rcms_threshold
        self.first_mask = np.asarray(first_mask)
        self.state = None
        self.ids = []
        self.banks = {}

    def _make_bank(self, anchor):
        if self.scheme == "base":
            return Bank(
                anchor,
                "native",
                rcms=(self.base_model == "sam2_large_rcms"),
                rcms_k=self.rcms_k,
                rcms_threshold=self.rcms_threshold,
            )
        if self.scheme == "appearance":
            return Bank(anchor, "sparse")
        if self.scheme == "coverage":
            return Layers(anchor, "coverage")
        if self.scheme == "coverage_emp":
            return Layers(anchor, "layered")
        if self.scheme == "hybrid_emp":
            return LayerAppearanceBank(anchor)
        raise ValueError(f"unknown scheme: {self.scheme}")

    @torch.inference_mode()
    def initialize(self):
        with _amp():
            if self.family == "sam2":
                state = init_stream_state_sam2(self.model, self.store)
            else:
                apply_flags(self.model, SAM3_CUSTOM_FLAGS)
                state = init_stream_state_sam3(self.model, self.store)

            first = self.first_mask.astype(np.uint8)
            ids = [int(i) for i in np.unique(first) if 0 < i < 255]
            if not ids:
                raise ValueError("first frame mask is empty")
            for i in ids:
                if self.family == "sam3":
                    self.model.add_new_mask(state, 0, i, torch.from_numpy(first == i))
                else:
                    self.model.add_new_mask(state, 0, i, first == i)
            self.model.propagate_in_video_preflight(state)
            feat = features(self.model, state, 0)
            banks = {}
            for j, i in enumerate(ids):
                out = state["output_dict_per_obj"][j]["cond_frame_outputs"][0]
                anchor = describe(0, out, torch.ones(3), feat)
                banks[i] = self._make_bank(anchor)
            self.state = state
            self.ids = ids
            self.banks = banks

    @torch.inference_mode()
    def step(self, t):
        if self.state is None:
            raise RuntimeError("engine not initialized")
        with _amp():
            if self.family == "sam3":
                apply_flags(self.model, SAM3_CUSTOM_FLAGS)
            feat = features(self.model, self.state, t)
            items = {}
            logits = {}
            for i, bank in self.banks.items():
                if isinstance(bank, Layers):
                    history, _ = bank.read(t, feat, rescue=False)
                else:
                    history = bank.read(t, feat)
                out, z, q = decode_frame(self.model, self.state, t, history)
                items[i] = describe(t, out, q, feat)
                logits[i] = z
            for i, bank in self.banks.items():
                item = items[i]
                others = [items[j] for j in self.banks if j != i]
                if isinstance(bank, Layers):
                    bank.write(item, others)
                else:
                    bank.write(item)
                bank.trace.update(q=item.q, visible=bool(item.visible))
            full = self.model._get_orig_video_res_output(
                self.state, torch.cat(list(logits.values()), 0)
            )[1]
            labels = indexed_result(full, self.ids)
            del full, logits, items
            return labels

    def close(self):
        self.state = None
        self.banks = {}
        gc.collect()


class Sam3NativeEngine:
    """Official SAM3 tracker propagation (built-in memory selection)."""

    def __init__(self, tracker, store, first_mask):
        self.tracker = tracker
        self.store = store
        self.first_mask = np.asarray(first_mask)
        self.state = None
        self.gen = None

    @torch.inference_mode()
    def initialize(self):
        with _amp():
            apply_flags(self.tracker, SAM3_NATIVE_FLAGS)
            state = init_stream_state_sam3(self.tracker, self.store)
            first = self.first_mask.astype(np.uint8)
            ids = [int(i) for i in np.unique(first) if 0 < i < 255]
            if not ids:
                raise ValueError("first frame mask is empty")
            for i in ids:
                self.tracker.add_new_mask(state, 0, i, torch.from_numpy(first == i))
            self.state = state
            self.gen = self.tracker.propagate_in_video(
                state,
                start_frame_idx=0,
                max_frame_num_to_track=None,
                reverse=False,
                propagate_preflight=True,
                tqdm_disable=True,
            )
            first_out = next(self.gen)
            if int(first_out[0]) != 0:
                raise RuntimeError("unexpected first propagated frame")

    @torch.inference_mode()
    def step(self, t):
        if self.gen is None:
            raise RuntimeError("engine not initialized")
        with _amp():
            apply_flags(self.tracker, SAM3_NATIVE_FLAGS)
            frame_idx, obj_ids, low_res, video_res, obj_scores = next(self.gen)
            if int(frame_idx) != int(t):
                raise RuntimeError(f"unexpected frame {frame_idx}, wanted {t}")
            labels = indexed_result(video_res.float(), [int(x) for x in obj_ids])
            del low_res, video_res, obj_scores
            return labels

    def close(self):
        self.gen = None
        self.state = None
        gc.collect()
