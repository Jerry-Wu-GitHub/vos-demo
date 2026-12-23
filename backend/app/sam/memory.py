"""Causal memory per object. Frame numbers are indices in the original video."""
from collections import deque
import copy
import math
from typing import Any, Optional

import torch
import torch.nn.functional as F

from .bank import (
    MemoryBank,
    insert_archive_item,
    is_reliable_item,
    pack_memory_history,
)
from .signals import Item, intersection_over_union

POLICY_MODES = (
    "native",
    "sparse",
    "coverage",
    "events",
    "layered",
    "hierarchy",
    "rebuild",
    "bidir",
)

COVERAGE_ARCHIVE_SIZE = 12


def appearance_similarity(first_item: Item, second_item: Item) -> float:
    """Return dot-product appearance similarity between two items."""
    return float(first_item.appearance @ second_item.appearance)


def classify_risk(
    item: Item,
    good_item: Item,
    other_items: list[Item],
) -> str:
    """Classify whether an item indicates missing, changed or conflicting memory."""
    if not is_reliable_item(item, good_item):
        return "low" if item.visible else "missing"
    if appearance_similarity(item, good_item) < 0.45:
        return "change"
    for other_item in other_items:
        if other_item.visible and other_item is not item:
            common_pixels = int((item.mask & other_item.mask).sum())
            minimum_pixels = min(
                int(item.mask.sum()),
                int(other_item.mask.sum()),
            )
            if common_pixels > 0.45 * minimum_pixels:
                return "conflict"
    return ""


def coverage_distance(first_item: Item, second_item: Item) -> float:
    """Measure temporal, appearance and scale distance between two items."""
    time_gap = min(
        1.0,
        abs(first_item.frame_index - second_item.frame_index) / 32,
    )
    scale_difference = min(
        1.0,
        abs(math.log(float(first_item.box[0] / second_item.box[0]))),
    )
    return (
        0.55 * (1 - appearance_similarity(first_item, second_item))
        + 0.30 * time_gap
        + 0.15 * scale_difference
    )


def coverage_item_value(candidate: Item, pool: list[Item]) -> float:
    """Score an archive candidate by quality and minimum coverage distance."""
    minimum_distance = min(
        (
            coverage_distance(candidate, other_item)
            for other_item in pool
            if other_item is not candidate
        ),
        default=0.0,
    )
    return (
        0.5 * candidate.quality_score
        + 0.2 * candidate.stability
        + 0.3 * minimum_distance
    )


def insert_coverage_item(
    pool: list[Item],
    item: Item,
    capacity: int,
) -> None:
    """Retain diverse time, appearance and scale under a fixed archive budget."""
    if not item.visible or item.quality_score < 0.55:
        return
    pool.append(item)
    if len(pool) <= capacity:
        return
    worst_index = 0
    worst_value = float("inf")
    for pool_index, candidate in enumerate(pool):
        candidate_value = coverage_item_value(candidate, pool)
        if candidate_value < worst_value:
            worst_value = candidate_value
            worst_index = pool_index
    pool.pop(worst_index)


def score_selection_candidate(
    candidate: Item,
    chosen_items: list[Item],
    query: torch.Tensor,
    anchor_item: Item,
) -> float:
    """Score an item for coverage/event stress selection."""
    redundancy = max(
        (
            appearance_similarity(candidate, chosen_item)
            for chosen_item in chosen_items
        ),
        default=0.0,
    )
    return (
        0.4 * float(candidate.appearance @ query)
        + 0.2 * appearance_similarity(candidate, anchor_item)
        + 0.25 * candidate.quality_score
        + 0.15 * candidate.stability
        - 0.2 * redundancy
    )


def appearance_archive_value(
    candidate: Item,
    archive: list[Item],
) -> float:
    """Score an archive member using appearance similarity to peers."""
    return (
        0.5 * candidate.quality_score
        + 0.2 * candidate.stability
        - 0.3 * max(
            (
                appearance_similarity(candidate, other_item)
                for other_item in archive
                if other_item is not candidate
            ),
            default=0.0,
        )
    )


def appearance_coverage_distance(
    first_item: Item,
    second_item: Item,
) -> float:
    """Distance metric used by the hybrid appearance/coverage archive."""
    time_gap = min(
        1.0,
        abs(first_item.frame_index - second_item.frame_index) / 32,
    )
    scale_difference = min(
        1.0,
        abs(math.log(float(first_item.box[0] / second_item.box[0]))),
    )
    return (
        0.55 * (1 - appearance_similarity(first_item, second_item))
        + 0.30 * time_gap
        + 0.15 * scale_difference
    )


def hybrid_archive_value(candidate: Item, archive: list[Item]) -> float:
    """Combine appearance and coverage archive scores for hybrid memory."""
    appearance_score = appearance_archive_value(candidate, archive)
    minimum_distance = min(
        (
            appearance_coverage_distance(candidate, other_item)
            for other_item in archive
            if other_item is not candidate
        ),
        default=0.0,
    )
    coverage_score = (
        0.5 * candidate.quality_score
        + 0.2 * candidate.stability
        + 0.3 * minimum_distance
    )
    return 0.5 * (appearance_score + coverage_score)


class LayeredMemoryPolicy:
    """Coverage/event layered memory policy with risk and boundary protection."""

    def __init__(self, anchor_item: Item, mode: str) -> None:
        """Validate mode and initialize layered archive containers."""
        if mode not in POLICY_MODES[2:] or anchor_item.frame_index != 0:
            raise ValueError("invalid layered policy or anchor")
        self.mode = mode
        self.anchor_item = anchor_item
        self.good_item = anchor_item
        self.last_item = anchor_item
        self.recent_items: list[Item] = []
        self.archive_items: list[Item] = []
        self.events: deque[Item] = deque(maxlen=4)
        self.pending_items: dict[int, str] = {}
        self.unsafe_frames: set[int] = set()
        self.in_event = False
        self.clean_frames = 0
        self.cooldown_frames = 0
        self.trace: dict[str, Any] = {}

    def select_items(
        self,
        frame_index: int,
        frame_features: torch.Tensor,
        rescue: bool = False,
    ) -> list[Item]:
        """Select recent and historical items for the current frame read."""
        if frame_index != self.last_item.frame_index + 1:
            raise ValueError("nonconsecutive read")
        recent_items = [
            item
            for item in self.recent_items
            if not rescue or item.frame_index <= self.good_item.frame_index
        ]
        pool = sorted(
            self.archive_items + list(self.events),
            key=lambda item: item.frame_index,
        )
        if (
            self.mode in ("coverage", "events", "layered")
            or not pool
        ):
            return recent_items + pool[-3:]
        stressed = self.in_event or self.cooldown_frames > 0 or rescue
        if not stressed:
            return recent_items + pool[-3:]
        return self.select_stressed_items(
            recent_items,
            pool,
            frame_features,
        )

    def select_stressed_items(
        self,
        recent_items: list[Item],
        pool: list[Item],
        frame_features: torch.Tensor,
    ) -> list[Item]:
        """Reserve one pre/post-event slot and favor recency under stress."""
        flat_features = frame_features.flatten(0, 1)
        combined_appearance = F.normalize(
            self.good_item.appearance + self.anchor_item.appearance,
            dim=0,
        )
        affinity = flat_features @ combined_appearance
        top_indices = affinity.topk(min(len(flat_features), 12)).indices
        query = F.normalize(flat_features[top_indices].mean(0), dim=0)
        chosen_items: list[Item] = []
        if self.events:
            chosen_items.append(self.events[-1])
            latest_event_frame = chosen_items[0].frame_index
            pool = [
                item for item in pool if item.frame_index != latest_event_frame
            ]
        while pool and len(chosen_items) < 6 - len(recent_items):
            best_index = 0
            best_score = float("-inf")
            for candidate_index, candidate in enumerate(pool):
                candidate_score = score_selection_candidate(
                    candidate,
                    chosen_items,
                    query,
                    self.anchor_item,
                )
                if candidate_score > best_score:
                    best_score = candidate_score
                    best_index = candidate_index
            chosen_items.append(pool.pop(best_index))
        return recent_items + chosen_items

    def read(
        self,
        frame_index: int,
        frame_features: torch.Tensor,
        rescue: bool = False,
    ) -> tuple[dict[str, dict[int, Any]], list[Item]]:
        """Return packed memory history and the selected item descriptors."""
        selected_items = self.select_items(frame_index, frame_features, rescue)
        self.trace = {
            "t": frame_index,
            "history": sorted(item.frame_index for item in selected_items),
            "event_slots": [item.frame_index for item in self.events],
            "stress": self.in_event or self.cooldown_frames > 0,
            "rescue": rescue,
        }
        packed_history = pack_memory_history(
            self.anchor_item,
            selected_items,
            frame_index,
        )
        ordered_items = [self.anchor_item] + sorted(
            selected_items,
            key=lambda item: item.frame_index,
        )
        return packed_history, ordered_items

    def mark_item(self, item: Item, tag: str) -> None:
        """Record an event-boundary frame into archival history."""
        if self.mode == "coverage":
            return
        self.trace[tag] = item.frame_index
        if item.frame_index == 0:
            return
        if any(
            recent_item.frame_index == item.frame_index
            for recent_item in self.recent_items
        ):
            self.pending_items[item.frame_index] = tag
        else:
            self.archive_items = [
                archived_item
                for archived_item in self.archive_items
                if archived_item.frame_index != item.frame_index
            ]
            if all(
                event_item.frame_index != item.frame_index
                for event_item in self.events
            ):
                self.events.append(item)

    def insert_history(self, old_item: Item, limit: int) -> None:
        """Insert an old recent item into the configured archive policy."""
        if self.mode == "events":
            insert_archive_item(self.archive_items, old_item, limit)
        else:
            insert_coverage_item(self.archive_items, old_item, limit)

    def write(
        self,
        item: Item,
        other_items: list[Item] = (),
    ) -> None:
        """Update layered memory state after observing a new frame item."""
        if item.frame_index != self.last_item.frame_index + 1:
            raise ValueError("nonconsecutive write")
        reason = classify_risk(item, self.good_item, list(other_items))
        self.trace.update(reason=reason, accepted=not reason)
        self.cooldown_frames = max(0, self.cooldown_frames - 1)
        self.recent_items.append(item)
        if reason:
            if not self.in_event:
                self.mark_item(self.good_item, "before")
            self.in_event = True
            self.clean_frames = 0
        else:
            self.clean_frames += 1
            if self.in_event and self.clean_frames >= 2:
                self.in_event = False
                self.cooldown_frames = 3
                self.mark_item(item, "after")
            if not self.in_event:
                self.good_item = item
        if len(self.recent_items) > 3:
            self.pop_old_recent_item()
        if reason or self.in_event:
            self.unsafe_frames.add(item.frame_index)
        while len(self.archive_items) + len(self.events) > COVERAGE_ARCHIVE_SIZE:
            self.archive_items.pop(0)
        self.last_item = item

    def pop_old_recent_item(self) -> None:
        """Move the oldest recent item into events or archive history."""
        old_item = self.recent_items.pop(0)
        if self.pending_items.pop(old_item.frame_index, None):
            self.events.append(old_item)
        elif self.mode == "coverage":
            self.insert_history(old_item, COVERAGE_ARCHIVE_SIZE)
        elif old_item.frame_index not in self.unsafe_frames:
            self.insert_history(
                old_item,
                COVERAGE_ARCHIVE_SIZE - len(self.events),
            )
        self.unsafe_frames.discard(old_item.frame_index)

    def fork(self) -> "LayeredMemoryPolicy":
        """Return a shallow copy with mutable containers duplicated."""
        branch = copy.copy(self)
        for attribute_name in (
            "recent_items",
            "archive_items",
            "events",
            "pending_items",
            "trace",
            "unsafe_frames",
        ):
            setattr(branch, attribute_name, getattr(self, attribute_name).copy())
        return branch


class LayerAppearanceMemoryPolicy(LayeredMemoryPolicy):
    """Hybrid + EMP (LayerAppearance): Appearance/Coverage average with EMP."""

    def __init__(self, anchor_item: Item) -> None:
        """Initialize the hybrid layered memory policy."""
        super().__init__(anchor_item, "layered")

    def insert_history(self, old_item: Item, limit: int) -> None:
        """Insert into archive using averaged appearance and coverage scores."""
        if not old_item.visible or old_item.quality_score < 0.55:
            return
        self.archive_items.append(old_item)
        if len(self.archive_items) <= limit:
            return
        worst_index = 0
        worst_value = float("inf")
        for archive_index, candidate in enumerate(self.archive_items):
            candidate_value = hybrid_archive_value(
                candidate,
                self.archive_items,
            )
            if candidate_value < worst_value:
                worst_value = candidate_value
                worst_index = archive_index
        self.archive_items.pop(worst_index)


def create_memory_policy(
    anchor_item: Item,
    mode: str,
    rcms_enabled: bool = False,
    rcms_k: int = 4,
    rcms_threshold: float = 0.6,
) -> MemoryBank | LayeredMemoryPolicy:
    """Create the memory policy object for the requested mode."""
    if mode in ("sparse", "native"):
        return MemoryBank(
            anchor_item,
            mode,
            rcms_enabled=rcms_enabled,
            rcms_k=rcms_k,
            rcms_threshold=rcms_threshold,
        )
    if mode == "layerapp":
        return LayerAppearanceMemoryPolicy(anchor_item)
    return LayeredMemoryPolicy(anchor_item, mode)
