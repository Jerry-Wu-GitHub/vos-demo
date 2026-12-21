"""Finite per-ID memory policies. Never relabel an old frame as the previous frame."""
import math
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from .signals import iou, slot_state

MODES = ("native", "fifo6", "log_trigger", "log_probe", "visibility", "box", "controller", "geometry", "query",
         "trigger", "qsg", "sparse", "commit", "probe", "flow")


def reliable(item, reference):
    """Observable proxy, not an amodal visibility ratio."""
    size = float(item.box[0]) / max(float(reference.box[0]), 1e-8)
    return (item.visible and item.q >= .6 and item.stability >= .55
            and .25 <= size <= 4. and item.presence >= .5)


def context(item, anchor, other, gap, cue):
    scale = float((item.box[0]+1e-6)/(anchor.box[0]+1e-6))
    return torch.tensor([item.q, math.tanh(item.presence/5), item.stability,
                         math.tanh(math.log(scale)), float(item.pointer @ anchor.pointer),
                         float(item.appearance @ anchor.appearance), iou(item.mask, other.mask),
                         float(item.memory @ other.memory), min(1., gap/12), cue])


def correspondence(item, current):
    """Sparse mutual 2D matches voting for a common displacement on the feature grid."""
    if len(item.samples) < 3:
        return 0.
    sim = item.samples @ current.flatten(0, 1).T
    values, idx = sim.max(1)
    mutual = sim.argmax(0)[idx] == torch.arange(len(idx))
    good = mutual & (values > .45)
    if good.sum() < 3:
        return 0.
    w = current.shape[1]
    offsets = torch.stack([idx//w, idx%w], dim=1) - item.xy
    translation = offsets[good].median(0).values
    support = good & ((offsets-translation).norm(dim=1) < 2.5)
    return float(values[support].sum()) / len(idx) if support.sum() >= 3 else 0.


def query_read(items, query, limit, votes=None):
    """Diversity-penalized readout. Keep whole encoded maps at their real indices."""
    result = []
    pending = list(items)
    while pending and len(result) < limit:
        def score(x):
            redundant = max((float(x.appearance @ y.appearance) for y in result), default=0.)
            base = .65*float(x.appearance @ query) + .35*x.q - .3*redundant
            return base if votes is None else base + .30*votes[x.t]
        result.append(pending.pop(max(range(len(pending)), key=lambda i: score(pending[i]))))
    return result


def archive_insert(archive, item, limit):
    """Prefer reliable, spatially and visually distinct views."""
    if not item.visible or item.q < .55:
        return
    archive.append(item)
    if len(archive) > limit:
        def value(a):
            similarity = max(.65*float(a.appearance @ b.appearance)+.35*iou(a.mask,b.mask)
                             for b in archive if b is not a)
            return .5*a.q + .2*a.stability - .3*similarity
        archive.pop(min(range(len(archive)), key=lambda i: value(archive[i])))


def pack(anchor, chosen, t, promoted=()):
    """SAM reads six recent spatial slots. Older selected maps use conditioning slots."""
    cond, recent = {0: anchor.out}, {}
    for x in sorted(chosen, key=lambda x: x.t):
        if not 0 < x.t < t or x.t in recent or x.t in cond:
            raise ValueError("duplicate or noncausal read")
        (recent if t-x.t <= 6 else cond)[x.t] = x.out
    added = 0
    for x in promoted:
        if not 0 < x.t < t or x.t in cond:
            continue
        if x.t in recent:
            recent.pop(x.t)
        else:
            added += 1
        cond[x.t] = x.out
    if len(cond)+len(recent) > 7+added:
        raise ValueError("spatial budget exceeded")
    return {"cond_frame_outputs": cond, "non_cond_frame_outputs": recent}


class Bank:
    def __init__(self, anchor, mode, head=None, *, sample=False, capacity=12,
                 rcms=False, rcms_k=4, rcms_threshold=0.6):
        if mode not in MODES or capacity < 1 or anchor.t != 0:
            raise ValueError("invalid bank")
        self.anchor = self.last = self.good = anchor
        self.mode, self.head, self.sample = mode, head, sample
        self.recent, self.archive = [], []
        self.capacity = capacity
        self.gap = 0
        self.trace = {}
        self.rcms = rcms
        self.rcms_k = rcms_k
        self.rcms_threshold = rcms_threshold
        self.rcms_triggered = False
        self.promoted = []

    def read(self, t, features):
        if t != self.last.t + 1:
            raise ValueError("expected consecutive original frames")
        self.trace = {"t": t}
        if self.mode in ("native", "box", "flow"):
            # Include the additional pointer-only history, as in native Small.
            cond = {0: self.anchor.out}
            recent = {x.t: x.out for x in self.recent}
            if self.rcms and self.promoted:
                for x in self.promoted:
                    if 0 < x.t < t:
                        cond[x.t] = x.out
                        recent.pop(x.t, None)
                self.trace["rcms_cond"] = sorted(x.t for x in self.promoted if 0 < x.t < t)
            self.trace["history"] = sorted(set(cond) | set(recent))
            return {"cond_frame_outputs": cond, "non_cond_frame_outputs": recent}
        chosen = self.recent[-6:]
        if self.mode in ("geometry", "query", "trigger", "log_trigger", "qsg", "sparse") and self.archive:
            if self.mode == "sparse":
                chosen = self.recent[-3:] + self.archive[-3:]
            elif self.mode == "geometry":
                ranked = sorted(((correspondence(a, features), a) for a in self.archive),
                                key=lambda pair: pair[0], reverse=True)
                matched = [a for s,a in ranked[:2] if s >= .22]
                chosen = self.recent[-(6-len(matched)):] + matched
            else:
                # Locate likely foreground by matching the last reliable appearance.
                flat = features.flatten(0, 1)
                similarity = flat @ self.good.appearance
                top = similarity.topk(min(12, len(similarity)))
                query = F.normalize(flat[top.indices].mean(0), dim=0)
                fetch = True
                if self.mode in ("trigger", "log_trigger"):
                    x = context(self.last, self.anchor, self.good, self.gap, float(top.values.mean()))
                    probability = None if self.mode == "log_trigger" else self.head(x).sigmoid().item()
                    self.trace.update(features=x.tolist(), probability=probability)
                    fetch = probability is not None and probability >= .5
                if fetch:
                    if self.mode == "qsg":
                        votes = {x.t: correspondence(x, features) for x in self.archive}
                        votes = {k: v if v >= .22 else 0. for k,v in votes.items()}
                        chosen = self.recent[-3:] + query_read(self.archive, query, 3, votes)
                    else:
                        chosen = self.recent[-2:] + query_read(self.archive+self.recent[:-2], query, 4)
        self.trace["history"] = sorted(x.t for x in chosen)
        if self.rcms and self.promoted:
            self.trace["rcms_cond"] = sorted(x.t for x in self.promoted if 0 < x.t < t)
            return pack(self.anchor, chosen, t, self.promoted)
        return pack(self.anchor, chosen, t)

    def write(self, item):
        if item.t != self.last.t+1:
            raise ValueError("out of order write")
        if self.rcms and not self.rcms_triggered and item.presence <= 0:
            self.rcms_triggered = True
            candidates = {x.t: x for x in (self.recent + self.archive)}
            picked = [x for t, x in sorted(candidates.items(), reverse=True)
                      if 0 < t < item.t and x.rcms_quality > self.rcms_threshold][:self.rcms_k]
            self.promoted = picked
            self.trace["rcms_promoted"] = [x.t for x in picked]
        ok = reliable(item, self.good)
        mode = self.mode
        accept = True
        if mode == "visibility":
            accept = ok
        elif mode in ("probe", "log_probe"):
            x = torch.cat([item.pointer, item.memory,
                           context(item, self.anchor, self.last, self.gap, float(item.visible))])
            prob = None if mode == "log_probe" else self.head(x).sigmoid().item()
            self.trace.update(features=x.tolist(), probability=prob)
            accept = prob is None or (item.visible and prob >= .5)
        elif mode == "commit":
            # One-step provisional read. Promote only after observing the next frame.
            if self.recent and self.recent[-1].t == item.t-1:
                pending = self.recent[-1]
                consistent = item.visible and (iou(item.mask,pending.mask) >= .3 or
                             float(item.appearance @ pending.appearance) >= .85)
                if not consistent:
                    self.trace["revoked"] = self.recent.pop().t
                else:
                    self.good = pending
                    self.trace["confirmed"] = pending.t
                    ok = reliable(item, self.good)
            accept = ok
        if accept:
            self.recent.append(item)
        if mode == "controller" and len(self.recent) == 7:
            state = slot_state([self.anchor]+self.recent)
            logits, value = self.head(state)
            dist = Categorical(logits=logits)
            act = dist.sample() if self.sample else logits.argmax()
            removed = self.recent.pop(int(act))
            self.trace.update(action=int(act), evicted=removed.t)
            if self.sample:
                self.trace.update(features=state.tolist(), old_logp=float(dist.log_prob(act)),
                                  value=float(value))
            accept = removed.t != item.t
        limit = 15 if mode in ("native","box","flow") else 6
        if mode in ("sparse","qsg"):
            limit = 3
        while len(self.recent) > limit:
            old = self.recent.pop(0)
            if mode in ("query", "geometry", "trigger", "log_trigger", "qsg", "sparse"):
                archive_insert(self.archive, old, self.capacity)
        self.trace["accepted"] = accept
        self.gap = 0 if item.visible else self.gap+1
        self.last = item
        if mode != "commit" and ok and accept:
            self.good = item
