"""Streaming VOS engines for the base models and memory optimization schemes."""
from contextlib import nullcontext
import gc
from typing import Any

import numpy as np
import torch

from .bank import MemoryBank
from .memory import LayerAppearanceMemoryPolicy, LayeredMemoryPolicy
from .signals import Item, describe
from .stream import (
    FrameStore,
    build_indexed_mask,
    decode_frame,
    extract_frame_features,
    init_stream_state_sam2,
    init_stream_state_sam3,
)


def build_autocast_context() -> Any:
    """Return a bfloat16 CUDA autocast context when CUDA is available."""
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


def apply_tracker_flags(
    tracker: Any,
    flags: dict[str, Any],
) -> None:
    """Apply tracker configuration flags as attributes."""
    for key, value in flags.items():
        setattr(tracker, key, value)


class MemoryPolicyEngine:
    """SAM2.1 and SAM3 tracker engine using the project memory policies."""

    def __init__(
        self,
        family: str,
        model: Any,
        store: FrameStore,
        first_mask: np.ndarray,
        scheme: str,
        base_model: str,
        rcms_k: int = 4,
        rcms_threshold: float = 0.6,
    ) -> None:
        """Store engine dependencies and inference configuration."""
        self.family = family
        self.model = model
        self.store = store
        self.scheme = scheme
        self.base_model = base_model
        self.rcms_k = rcms_k
        self.rcms_threshold = rcms_threshold
        self.first_mask = np.asarray(first_mask)
        self.state: dict[str, Any] | None = None
        self.object_ids: list[int] = []
        self.policies: dict[int, MemoryBank | LayeredMemoryPolicy] = {}

    def create_policy(
        self,
        anchor_item: Item,
    ) -> MemoryBank | LayeredMemoryPolicy:
        """Create the memory policy matching the selected optimization scheme."""
        if self.scheme == "base":
            return MemoryBank(
                anchor_item,
                "native",
                rcms_enabled=(self.base_model == "sam2_large_rcms"),
                rcms_k=self.rcms_k,
                rcms_threshold=self.rcms_threshold,
            )
        if self.scheme == "appearance":
            return MemoryBank(anchor_item, "sparse")
        if self.scheme == "coverage":
            return LayeredMemoryPolicy(anchor_item, "coverage")
        if self.scheme == "coverage_emp":
            return LayeredMemoryPolicy(anchor_item, "layered")
        if self.scheme == "hybrid_emp":
            return LayerAppearanceMemoryPolicy(anchor_item)
        raise ValueError(f"unknown scheme: {self.scheme}")

    @torch.inference_mode()
    def initialize(self) -> None:
        """Initialize model stream state and per-object memory policies."""
        with build_autocast_context():
            if self.family == "sam2":
                state = init_stream_state_sam2(self.model, self.store)
            else:
                apply_tracker_flags(self.model, SAM3_CUSTOM_FLAGS)
                state = init_stream_state_sam3(self.model, self.store)

            first_mask = self.first_mask.astype(np.uint8)
            object_ids = [
                int(object_id)
                for object_id in np.unique(first_mask)
                if 0 < object_id < 255
            ]
            if not object_ids:
                raise ValueError("first frame mask is empty")
            for object_id in object_ids:
                if self.family == "sam3":
                    self.model.add_new_mask(
                        state,
                        0,
                        object_id,
                        torch.from_numpy(first_mask == object_id),
                    )
                else:
                    self.model.add_new_mask(
                        state,
                        0,
                        object_id,
                        first_mask == object_id,
                    )
            self.model.propagate_in_video_preflight(state)
            frame_features = extract_frame_features(self.model, state, 0)
            policies: dict[int, MemoryBank | LayeredMemoryPolicy] = {}
            for object_position, object_id in enumerate(object_ids):
                output = state["output_dict_per_obj"][object_position][
                    "cond_frame_outputs"
                ][0]
                anchor_item = describe(
                    0,
                    output,
                    torch.ones(3),
                    frame_features,
                )
                policies[object_id] = self.create_policy(anchor_item)
            self.state = state
            self.object_ids = object_ids
            self.policies = policies

    @torch.inference_mode()
    def step(self, frame_index: int) -> np.ndarray:
        """Run one frame inference step and return the indexed label mask."""
        if self.state is None:
            raise RuntimeError("engine not initialized")
        with build_autocast_context():
            if self.family == "sam3":
                apply_tracker_flags(self.model, SAM3_CUSTOM_FLAGS)
            frame_features = extract_frame_features(
                self.model,
                self.state,
                frame_index,
            )
            items: dict[int, Item] = {}
            logits: dict[int, torch.Tensor] = {}
            for object_id, policy in self.policies.items():
                if isinstance(policy, LayeredMemoryPolicy):
                    history, _ = policy.read(
                        frame_index,
                        frame_features,
                        rescue=False,
                    )
                else:
                    history = policy.read(frame_index, frame_features)
                output, frame_logits, quality = decode_frame(
                    self.model,
                    self.state,
                    frame_index,
                    history,
                )
                items[object_id] = describe(
                    frame_index,
                    output,
                    quality,
                    frame_features,
                )
                logits[object_id] = frame_logits
            for object_id, policy in self.policies.items():
                item = items[object_id]
                other_items = [
                    items[other_id]
                    for other_id in self.policies
                    if other_id != object_id
                ]
                if isinstance(policy, LayeredMemoryPolicy):
                    policy.write(item, other_items)
                else:
                    policy.write(item)
                policy.trace.update(
                    q=item.quality_score,
                    visible=bool(item.visible),
                )
            full_mask = self.model._get_orig_video_res_output(
                self.state,
                torch.cat(list(logits.values()), 0),
            )[1]
            labels = build_indexed_mask(full_mask, self.object_ids)
            del full_mask, logits, items
            return labels

    def close(self) -> None:
        """Release engine state and run garbage collection."""
        self.state = None
        self.policies = {}
        gc.collect()


class Sam3NativeEngine:
    """Official SAM3 tracker propagation with built-in memory selection."""

    def __init__(
        self,
        tracker: Any,
        store: FrameStore,
        first_mask: np.ndarray,
    ) -> None:
        """Store tracker, frame store and first-frame mask."""
        self.tracker = tracker
        self.store = store
        self.first_mask = np.asarray(first_mask)
        self.state: dict[str, Any] | None = None
        self.generator: Any = None

    @torch.inference_mode()
    def initialize(self) -> None:
        """Initialize tracker state and prime the propagation generator."""
        with build_autocast_context():
            apply_tracker_flags(self.tracker, SAM3_NATIVE_FLAGS)
            state = init_stream_state_sam3(self.tracker, self.store)
            first_mask = self.first_mask.astype(np.uint8)
            object_ids = [
                int(object_id)
                for object_id in np.unique(first_mask)
                if 0 < object_id < 255
            ]
            if not object_ids:
                raise ValueError("first frame mask is empty")
            for object_id in object_ids:
                self.tracker.add_new_mask(
                    state,
                    0,
                    object_id,
                    torch.from_numpy(first_mask == object_id),
                )
            self.state = state
            self.generator = self.tracker.propagate_in_video(
                state,
                start_frame_idx=0,
                max_frame_num_to_track=None,
                reverse=False,
                propagate_preflight=True,
                tqdm_disable=True,
            )
            first_output = next(self.generator)
            if int(first_output[0]) != 0:
                raise RuntimeError("unexpected first propagated frame")

    @torch.inference_mode()
    def step(self, frame_index: int) -> np.ndarray:
        """Propagate one frame and return its indexed label mask."""
        if self.generator is None:
            raise RuntimeError("engine not initialized")
        with build_autocast_context():
            apply_tracker_flags(self.tracker, SAM3_NATIVE_FLAGS)
            (
                output_frame_index,
                object_ids,
                low_resolution_masks,
                video_resolution_masks,
                object_scores,
            ) = next(self.generator)
            if int(output_frame_index) != int(frame_index):
                raise RuntimeError(
                    f"unexpected frame {output_frame_index}, wanted {frame_index}"
                )
            labels = build_indexed_mask(
                video_resolution_masks.float(),
                [int(object_id) for object_id in object_ids],
            )
            del low_resolution_masks, video_resolution_masks, object_scores
            return labels

    def close(self) -> None:
        """Release engine generator and state references."""
        self.generator = None
        self.state = None
        gc.collect()
