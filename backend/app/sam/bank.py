"""Finite per-ID memory policies. Never relabel an old frame as the previous frame."""
import math
from typing import Any, Optional

import torch
from torch.distributions import Categorical
import torch.nn.functional as F

from .signals import Item, build_slot_state, intersection_over_union

MEMORY_MODES = (
    "native",
    "fifo6",
    "log_trigger",
    "log_probe",
    "visibility",
    "box",
    "controller",
    "geometry",
    "query",
    "trigger",
    "qsg",
    "sparse",
    "commit",
    "probe",
    "flow",
)

ARCHIVE_MODES = (
    "query",
    "geometry",
    "trigger",
    "log_trigger",
    "qsg",
    "sparse",
)


def is_reliable_item(item: Item, reference: Item) -> bool:
    """Observable reliability proxy, not an amodal visibility ratio."""
    size_ratio = float(item.box[0]) / max(float(reference.box[0]), 1e-8)
    return (
        item.visible
        and item.quality_score >= 0.6
        and item.stability >= 0.55
        and 0.25 <= size_ratio <= 4.0
        and item.presence >= 0.5
    )


def build_policy_context(
    item: Item,
    anchor_item: Item,
    other_item: Item,
    gap_frames: int,
    cue: float,
) -> torch.Tensor:
    """Build the low-dimensional context vector used by probe/trigger heads."""
    scale = float((item.box[0] + 1e-6) / (anchor_item.box[0] + 1e-6))
    return torch.tensor(
        [
            item.quality_score,
            math.tanh(item.presence / 5),
            item.stability,
            math.tanh(math.log(scale)),
            float(item.pointer @ anchor_item.pointer),
            float(item.appearance @ anchor_item.appearance),
            intersection_over_union(item.mask, other_item.mask),
            float(item.memory @ other_item.memory),
            min(1.0, gap_frames / 12),
            cue,
        ]
    )


def compute_correspondence(
    item: Item,
    current_features: torch.Tensor,
) -> float:
    """Vote for a common displacement using sparse mutual feature matches."""
    if len(item.samples) < 3:
        return 0.0
    similarity = item.samples @ current_features.flatten(0, 1).T
    values, indices = similarity.max(1)
    mutual = similarity.argmax(0)[indices] == torch.arange(len(indices))
    good_matches = mutual & (values > 0.45)
    if good_matches.sum() < 3:
        return 0.0
    width = current_features.shape[1]
    offsets = (
        torch.stack([indices // width, indices % width], dim=1) - item.coordinates
    )
    translation = offsets[good_matches].median(0).values
    support = good_matches & ((offsets - translation).norm(dim=1) < 2.5)
    if support.sum() < 3:
        return 0.0
    return float(values[support].sum()) / len(indices)


def score_query_candidate(
    candidate: Item,
    query: torch.Tensor,
    selected_items: list[Item],
    votes: Optional[dict[int, float]],
) -> float:
    """Score an archive candidate for diversity-penalized query readout."""
    redundancy = max(
        (float(candidate.appearance @ other.appearance) for other in selected_items),
        default=0.0,
    )
    base_score = (
        0.65 * float(candidate.appearance @ query)
        + 0.35 * candidate.quality_score
        - 0.3 * redundancy
    )
    if votes is None:
        return base_score
    return base_score + 0.30 * votes[candidate.frame_index]


def select_diverse_items(
    items: list[Item],
    query: torch.Tensor,
    limit: int,
    votes: Optional[dict[int, float]] = None,
) -> list[Item]:
    """Select items by diversity-penalized readout, keeping real frame indices."""
    result: list[Item] = []
    pending_items = list(items)
    while pending_items and len(result) < limit:
        best_index = 0
        best_score = float("-inf")
        for candidate_index, candidate in enumerate(pending_items):
            candidate_score = score_query_candidate(candidate, query, result, votes)
            if candidate_score > best_score:
                best_score = candidate_score
                best_index = candidate_index
        result.append(pending_items.pop(best_index))
    return result


def archive_item_value(candidate: Item, archive: list[Item]) -> float:
    """Score an archive member so reliable, diverse views are preferred."""
    similarity = max(
        (
            0.65 * float(candidate.appearance @ other.appearance)
            + 0.35 * intersection_over_union(candidate.mask, other.mask)
            for other in archive
            if other is not candidate
        ),
        default=0.0,
    )
    return (
        0.5 * candidate.quality_score
        + 0.2 * candidate.stability
        - 0.3 * similarity
    )


def insert_archive_item(archive: list[Item], item: Item, limit: int) -> None:
    """Insert an item into the archive and evict the least valuable member."""
    if not item.visible or item.quality_score < 0.55:
        return
    archive.append(item)
    if len(archive) <= limit:
        return
    worst_index = 0
    worst_value = float("inf")
    for archive_index, candidate in enumerate(archive):
        candidate_value = archive_item_value(candidate, archive)
        if candidate_value < worst_value:
            worst_value = candidate_value
            worst_index = archive_index
    archive.pop(worst_index)


def pack_memory_history(
    anchor_item: Item,
    chosen_items: list[Item],
    frame_index: int,
    promoted_items: tuple[Item, ...] | list[Item] = (),
) -> dict[str, dict[int, dict[str, Any]]]:
    """Pack selected maps into SAM conditioning and recent memory slots."""
    conditioning_outputs: dict[int, Any] = {0: anchor_item.output}
    recent_outputs: dict[int, Any] = {}
    for item in sorted(chosen_items, key=lambda chosen: chosen.frame_index):
        if (
            not 0 < item.frame_index < frame_index
            or item.frame_index in recent_outputs
            or item.frame_index in conditioning_outputs
        ):
            raise ValueError("duplicate or noncausal read")
        if frame_index - item.frame_index <= 6:
            recent_outputs[item.frame_index] = item.output
        else:
            conditioning_outputs[item.frame_index] = item.output
    added_count = 0
    for item in promoted_items:
        if not 0 < item.frame_index < frame_index:
            continue
        if item.frame_index in conditioning_outputs:
            continue
        if item.frame_index in recent_outputs:
            recent_outputs.pop(item.frame_index)
        else:
            added_count += 1
        conditioning_outputs[item.frame_index] = item.output
    if len(conditioning_outputs) + len(recent_outputs) > 7 + added_count:
        raise ValueError("spatial budget exceeded")
    return {
        "cond_frame_outputs": conditioning_outputs,
        "non_cond_frame_outputs": recent_outputs,
    }


class MemoryBank:
    """Per-object memory bank implementing the sparse and baseline policies."""

    def __init__(
        self,
        anchor_item: Item,
        mode: str,
        head: Optional[Any] = None,
        *,
        sampling: bool = False,
        capacity: int = 12,
        rcms_enabled: bool = False,
        rcms_k: int = 4,
        rcms_threshold: float = 0.6,
    ) -> None:
        """Validate policy parameters and initialize memory slot containers."""
        if mode not in MEMORY_MODES or capacity < 1 or anchor_item.frame_index != 0:
            raise ValueError("invalid bank")
        self.anchor_item = anchor_item
        self.last_item = anchor_item
        self.good_item = anchor_item
        self.mode = mode
        self.head = head
        self.sampling = sampling
        self.recent_items: list[Item] = []
        self.archive_items: list[Item] = []
        self.capacity = capacity
        self.gap_frames = 0
        self.trace: dict[str, Any] = {}
        self.rcms_enabled = rcms_enabled
        self.rcms_k = rcms_k
        self.rcms_threshold = rcms_threshold
        self.rcms_triggered = False
        self.promoted_items: list[Item] = []

    def read(
        self,
        frame_index: int,
        frame_features: torch.Tensor,
    ) -> dict[str, dict[int, Any]]:
        """Build the memory read record for the requested frame."""
        if frame_index != self.last_item.frame_index + 1:
            raise ValueError("expected consecutive original frames")
        self.trace = {"t": frame_index}
        if self.mode in ("native", "box", "flow"):
            return self.read_baseline_history(frame_index)
        chosen_items = self.select_history_items(frame_index, frame_features)
        self.trace["history"] = sorted(
            item.frame_index for item in chosen_items
        )
        if self.rcms_enabled and self.promoted_items:
            self.trace["rcms_cond"] = sorted(
                item.frame_index
                for item in self.promoted_items
                if 0 < item.frame_index < frame_index
            )
            return pack_memory_history(
                self.anchor_item,
                chosen_items,
                frame_index,
                self.promoted_items,
            )
        return pack_memory_history(self.anchor_item, chosen_items, frame_index)

    def read_baseline_history(
        self,
        frame_index: int,
    ) -> dict[str, dict[int, Any]]:
        """Build native-style memory slots including optional RCMS promotions."""
        conditioning_outputs = {0: self.anchor_item.output}
        recent_outputs = {
            item.frame_index: item.output for item in self.recent_items
        }
        if self.rcms_enabled and self.promoted_items:
            for item in self.promoted_items:
                if 0 < item.frame_index < frame_index:
                    conditioning_outputs[item.frame_index] = item.output
                    recent_outputs.pop(item.frame_index, None)
            self.trace["rcms_cond"] = sorted(
                item.frame_index
                for item in self.promoted_items
                if 0 < item.frame_index < frame_index
            )
        self.trace["history"] = sorted(
            set(conditioning_outputs) | set(recent_outputs)
        )
        return {
            "cond_frame_outputs": conditioning_outputs,
            "non_cond_frame_outputs": recent_outputs,
        }

    def select_history_items(
        self,
        frame_index: int,
        frame_features: torch.Tensor,
    ) -> list[Item]:
        """Select recent and archived items according to the memory mode."""
        chosen_items = self.recent_items[-6:]
        mode_uses_archive = self.mode in (
            "geometry",
            "query",
            "trigger",
            "log_trigger",
            "qsg",
            "sparse",
        )
        if not (mode_uses_archive and self.archive_items):
            return chosen_items
        if self.mode == "sparse":
            return self.recent_items[-3:] + self.archive_items[-3:]
        if self.mode == "geometry":
            ranked_pairs = sorted(
                (
                    (compute_correspondence(item, frame_features), item)
                    for item in self.archive_items
                ),
                key=lambda pair: pair[0],
                reverse=True,
            )
            matched_items = [
                item for score, item in ranked_pairs[:2] if score >= 0.22
            ]
            return self.recent_items[-(6 - len(matched_items)):] + matched_items
        return self.select_query_items(frame_index, frame_features, chosen_items)

    def select_query_items(
        self,
        frame_index: int,
        frame_features: torch.Tensor,
        default_items: list[Item],
    ) -> list[Item]:
        """Locate foreground with the last reliable appearance and query archive."""
        flat_features = frame_features.flatten(0, 1)
        similarity = flat_features @ self.good_item.appearance
        top_values, top_indices = similarity.topk(min(12, len(similarity)))
        query = F.normalize(flat_features[top_indices].mean(0), dim=0)
        should_fetch = True
        if self.mode in ("trigger", "log_trigger"):
            context_vector = build_policy_context(
                self.last_item,
                self.anchor_item,
                self.good_item,
                self.gap_frames,
                float(top_values.mean()),
            )
            probability = (
                None
                if self.mode == "log_trigger"
                else self.head(context_vector).sigmoid().item()
            )
            self.trace.update(
                features=context_vector.tolist(),
                probability=probability,
            )
            should_fetch = probability is not None and probability >= 0.5
        if not should_fetch:
            return default_items
        if self.mode == "qsg":
            votes = {
                item.frame_index: compute_correspondence(item, frame_features)
                for item in self.archive_items
            }
            votes = {
                key: value if value >= 0.22 else 0.0
                for key, value in votes.items()
            }
            return self.recent_items[-3:] + select_diverse_items(
                self.archive_items,
                query,
                3,
                votes,
            )
        return self.recent_items[-2:] + select_diverse_items(
            self.archive_items + self.recent_items[:-2],
            query,
            4,
        )

    def write(self, item: Item) -> None:
        """Accept or reject an item and update memory, archive and trace state."""
        if item.frame_index != self.last_item.frame_index + 1:
            raise ValueError("out of order write")
        if (
            self.rcms_enabled
            and not self.rcms_triggered
            and item.presence <= 0
        ):
            self.promote_rcms_candidates(item)
        reliable = is_reliable_item(item, self.good_item)
        accepted = self.apply_write_policy(item, reliable)
        if accepted:
            self.recent_items.append(item)
        if self.mode == "controller" and len(self.recent_items) == 7:
            accepted = self.apply_controller_eviction(item, accepted)
        limit = self.get_recent_limit()
        while len(self.recent_items) > limit:
            old_item = self.recent_items.pop(0)
            if self.mode in ARCHIVE_MODES:
                insert_archive_item(self.archive_items, old_item, self.capacity)
        self.trace["accepted"] = accepted
        self.gap_frames = 0 if item.visible else self.gap_frames + 1
        self.last_item = item
        if self.mode != "commit" and reliable and accepted:
            self.good_item = item

    def promote_rcms_candidates(self, item: Item) -> None:
        """Select high-quality earlier frames when RCMS detects disappearance."""
        self.rcms_triggered = True
        candidates = {
            candidate.frame_index: candidate
            for candidate in (self.recent_items + self.archive_items)
        }
        picked_items = [
            candidate
            for frame_index, candidate in sorted(
                candidates.items(),
                reverse=True,
            )
            if 0 < frame_index < item.frame_index
            and candidate.rcms_quality > self.rcms_threshold
        ][: self.rcms_k]
        self.promoted_items = picked_items
        self.trace["rcms_promoted"] = [
            candidate.frame_index for candidate in picked_items
        ]

    def apply_write_policy(self, item: Item, reliable: bool) -> bool:
        """Compute whether the current item is accepted by the active policy."""
        if self.mode == "visibility":
            return reliable
        if self.mode in ("probe", "log_probe"):
            return self.apply_probe_policy(item)
        if self.mode == "commit":
            return self.apply_commit_policy(item, reliable)
        return True

    def apply_probe_policy(self, item: Item) -> bool:
        """Decide acceptance with a learned or logging probe head."""
        context_vector = torch.cat(
            [
                item.pointer,
                item.memory,
                build_policy_context(
                    item,
                    self.anchor_item,
                    self.last_item,
                    self.gap_frames,
                    float(item.visible),
                ),
            ]
        )
        probability = (
            None
            if self.mode == "log_probe"
            else self.head(context_vector).sigmoid().item()
        )
        self.trace.update(
            features=context_vector.tolist(),
            probability=probability,
        )
        return probability is None or (item.visible and probability >= 0.5)

    def apply_commit_policy(self, item: Item, reliable: bool) -> bool:
        """Use one-step provisional reads and confirm after the next frame."""
        if (
            self.recent_items
            and self.recent_items[-1].frame_index == item.frame_index - 1
        ):
            pending_item = self.recent_items[-1]
            consistent = item.visible and (
                intersection_over_union(item.mask, pending_item.mask) >= 0.3
                or float(item.appearance @ pending_item.appearance) >= 0.85
            )
            if not consistent:
                self.trace["revoked"] = self.recent_items.pop().frame_index
            else:
                self.good_item = pending_item
                self.trace["confirmed"] = pending_item.frame_index
                reliable = is_reliable_item(item, self.good_item)
        return reliable

    def apply_controller_eviction(self, item: Item, accepted: bool) -> bool:
        """Sample or select a slot eviction action from the controller head."""
        state = build_slot_state([self.anchor_item] + self.recent_items)
        logits, value = self.head(state)
        distribution = Categorical(logits=logits)
        action = (
            distribution.sample() if self.sampling else logits.argmax()
        )
        removed_item = self.recent_items.pop(int(action))
        self.trace.update(
            action=int(action),
            evicted=removed_item.frame_index,
        )
        if self.sampling:
            self.trace.update(
                features=state.tolist(),
                old_logp=float(distribution.log_prob(action)),
                value=float(value),
            )
        return removed_item.frame_index != item.frame_index

    def get_recent_limit(self) -> int:
        """Return the recent-slot budget for the current memory mode."""
        if self.mode in ("native", "box", "flow"):
            return 15
        if self.mode in ("sparse", "qsg"):
            return 3
        return 6
