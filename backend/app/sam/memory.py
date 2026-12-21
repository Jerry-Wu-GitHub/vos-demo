"""Causal memory per object. Frame numbers are indices in the original video."""
import math
from collections import deque
import torch
import torch.nn.functional as F

from .bank import Bank, archive_insert, pack, reliable

MODES = ('native', 'sparse', 'coverage', 'events', 'layered', 'hierarchy', 'rebuild', 'bidir')


def sim(a, b):
    return float(a.appearance @ b.appearance)


def risk(item, good, others):
    if not reliable(item, good):
        return 'low' if item.visible else 'missing'
    if sim(item, good) < .45:
        return 'change'
    for b in others:
        if b.visible and b is not item:
            common = int((item.mask & b.mask).sum())
            if common > .45 * min(int(item.mask.sum()), int(b.mask.sum())):
                return 'conflict'
    return ''


def coverage_insert(pool, a, capacity):
    """Retain diverse time, appearance and scale under a fixed archive budget."""
    if not a.visible or a.q < .55:
        return
    pool.append(a)
    if len(pool) > capacity:
        def value(x):
            def distance(y):
                gap = min(1., abs(x.t-y.t)/32)
                scale = min(1., abs(math.log(float(x.box[0]/y.box[0]))))
                return .55*(1-sim(x,y)) + .30*gap + .15*scale
            return .5*x.q + .2*x.stability + .3*min(distance(y) for y in pool if y is not x)
        pool.pop(min(range(len(pool)), key=lambda i: value(pool[i])))


class Layers:
    def __init__(self, anchor, mode):
        if mode not in MODES[2:] or anchor.t:
            raise ValueError('invalid layered policy or anchor')
        self.mode = mode
        self.anchor = self.good = self.last = anchor
        self.recent, self.archive = [], []
        self.events = deque(maxlen=4)
        self.pending = {}
        self._unsafe = set()
        self.in_event = False
        self.clean = self.cooldown = 0
        self.trace = {}

    def select(self, t, features, rescue=False):
        if t != self.last.t+1:
            raise ValueError('nonconsecutive read')
        # On the recovery path, do not read unconfirmed recent predictions.
        recent = [a for a in self.recent if not rescue or a.t <= self.good.t]
        pool = sorted(self.archive + list(self.events), key=lambda a:a.t)
        if self.mode in ('coverage','events','layered') or not pool:
            return recent + pool[-3:]
        # Reserve one pre/post-event slot during risk. Normal reads favor recency.
        stressed = self.in_event or self.cooldown > 0 or rescue
        if not stressed:
            return recent + pool[-3:]
        flat = features.flatten(0,1)
        affinity = flat @ F.normalize(self.good.appearance+self.anchor.appearance, dim=0)
        query = F.normalize(flat[affinity.topk(min(len(flat),12)).indices].mean(0), dim=0)
        chosen = []
        if self.events:
            chosen.append(self.events[-1])
            pool = [a for a in pool if a.t != chosen[0].t]
        while pool and len(chosen) < 6-len(recent):
            def score(a):
                redundancy = max((sim(a,b) for b in chosen), default=0.)
                return (.4*float(a.appearance@query) + .2*sim(a,self.anchor)
                        + .25*a.q + .15*a.stability - .2*redundancy)
            chosen.append(pool.pop(max(range(len(pool)), key=lambda i: score(pool[i]))))
        return recent + chosen

    def read(self, t, features, rescue=False):
        selected = self.select(t, features, rescue)
        self.trace = dict(t=t, history=sorted(a.t for a in selected),
                          event_slots=[a.t for a in self.events],
                          stress=self.in_event or self.cooldown>0, rescue=rescue)
        return pack(self.anchor, selected, t), [self.anchor]+sorted(selected,key=lambda a:a.t)

    def mark(self, item, tag):
        if self.mode == 'coverage':
            return
        self.trace[tag] = item.t
        if item.t == 0:
            return
        if any(a.t == item.t for a in self.recent):
            self.pending[item.t] = tag
        else:
            # A long low-confidence interval may have displaced the last clean view.
            self.archive = [a for a in self.archive if a.t != item.t]
            if all(a.t != item.t for a in self.events):
                self.events.append(item)

    def insert_history(self,old,limit):
        if self.mode=='events':
            archive_insert(self.archive,old,limit)
        else:
            coverage_insert(self.archive,old,limit)

    def write(self, item, others=()):
        if item.t != self.last.t+1:
            raise ValueError('nonconsecutive write')
        reason = risk(item,self.good,others)
        self.trace.update(reason=reason, accepted=not reason)
        self.cooldown = max(0,self.cooldown-1)
        self.recent.append(item)
        if reason:
            if not self.in_event:
                self.mark(self.good, 'before')
            self.in_event, self.clean = True, 0
        else:
            self.clean += 1
            if self.in_event and self.clean >= 2:
                self.in_event, self.cooldown = False, 3
                self.mark(item,'after')
            if not self.in_event:
                self.good = item
        if len(self.recent)>3:
            old = self.recent.pop(0)
            if self.pending.pop(old.t,None):
                self.events.append(old)
            elif self.mode=='coverage':
                self.insert_history(old,12)
            elif old.t not in self._unsafe:
                self.insert_history(old,12-len(self.events))
            self._unsafe.discard(old.t)
        if reason or self.in_event:
            self._unsafe.add(item.t)
        while len(self.archive)+len(self.events)>12:
            self.archive.pop(0)
        self.last = item

    def fork(self):
        # Compact SAM records are immutable here. Only copy mutable containers.
        import copy
        branch = copy.copy(self)
        for key in ('recent','archive','events','pending','trace','_unsafe'):
            setattr(branch,key,getattr(self,key).copy())
        return branch


class LayerAppearanceBank(Layers):
    """Hybrid + EMP (LayerAppearance): Appearance/Coverage average with EMP."""

    def __init__(self, anchor):
        super().__init__(anchor, 'layered')

    def insert_history(self, old, limit):
        if not old.visible or old.q < .55:
            return
        self.archive.append(old)
        if len(self.archive) > limit:
            def value(x):
                def redundancy(y):
                    return sim(x, y)
                appearance = .5*x.q + .2*x.stability - .3*max(
                    redundancy(y) for y in self.archive if y is not x)
                def distance(y):
                    gap = min(1., abs(x.t-y.t)/32)
                    scale = min(1., abs(math.log(float(x.box[0]/y.box[0]))))
                    return .55*(1-sim(x, y)) + .30*gap + .15*scale
                coverage = .5*x.q + .2*x.stability + .3*min(
                    distance(y) for y in self.archive if y is not x)
                return .5*(appearance + coverage)
            self.archive.pop(min(range(len(self.archive)), key=lambda i: value(self.archive[i])))


def create(anchor, mode, rcms=False, rcms_k=4, rcms_threshold=0.6):
    if mode in ('sparse', 'native'):
        return Bank(anchor, mode, rcms=rcms, rcms_k=rcms_k, rcms_threshold=rcms_threshold)
    if mode == 'layerapp':
        return LayerAppearanceBank(anchor)
    return Layers(anchor, mode)
