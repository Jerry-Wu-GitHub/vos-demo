"""Per-object descriptors on CPU. No future frames, labels or external models."""
from dataclasses import dataclass
import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def iou(a, b):
    return float((a & b).sum()) / max(1, int((a | b).sum()))


@dataclass
class Item:
    t: int
    out: dict
    mask: torch.Tensor
    box: torch.Tensor
    quality: torch.Tensor
    presence: float
    stability: float
    pointer: torch.Tensor
    memory: torch.Tensor
    appearance: torch.Tensor
    samples: torch.Tensor
    xy: torch.Tensor
    rcms_quality: float = 0.0

    @property
    def visible(self):
        return self.presence > 0 and self.box[0].item() > 0

    @property
    def q(self):
        return float(self.quality.max())


def describe(t, out, quality, features):
    # features are pre-memory [H,W,256]. out is the compact predictor record.
    # The predictor offloads masks non-blockingly. Read the device scalar first
    # so earlier copies on the same stream finish before CPU descriptor access.
    presence = float(out["object_score_logits"].item())
    z = out["pred_masks"][0, 0].float().cpu()
    mask = z > 0
    yy, xx = torch.where(mask)
    box = torch.zeros(5)
    h, w = mask.shape
    if len(xx):
        box = torch.tensor([len(xx)/(h*w), (xx.float().mean()+.5)/w, (yy.float().mean()+.5)/h,
                            (xx.max()-xx.min()+1)/w, (yy.max()-yy.min()+1)/h])
    mem = out["maskmem_features"][0].float().cpu().permute(1, 2, 0)
    if mem.shape[:2] != features.shape[:2] or mem.size(-1) != 64:
        raise ValueError("unexpected memory feature shape")
    weights = F.interpolate(mask.float()[None, None], size=mem.shape[:2], mode="area")[0, 0]
    def pool(x):
        return F.normalize((x*weights[..., None]).sum((0, 1)), dim=0)
    coords = torch.nonzero(weights > 0)
    if len(coords) > 16:
        coords = coords[torch.linspace(0, len(coords)-1, 16).long()]
    patches = features[coords[:, 0], coords[:, 1]]
    ptr = out["obj_ptr"].detach().float().cpu().flatten()
    pos = z > 0
    maskness = float(torch.sigmoid(z[pos]).mean()) if bool(pos.any()) else 0.0
    rcms_q = float(torch.sigmoid(out["object_score_logits"].float()).reshape(-1)[0]) * float(quality.max()) * maskness
    return Item(t, out, mask, box, quality.float().cpu().flatten(),
                presence, iou(z > 1, z > -1),
                F.normalize(ptr, dim=0), pool(mem), pool(features),
                F.normalize(patches, dim=-1), coords.float(), rcms_q)


def box_prompt(prev, image_size, device):
    """SAM box corners use special point labels 2 and 3, in model pixels."""
    if not prev.visible or prev.q < .65 or prev.stability < .55:
        return None
    y, x = torch.where(prev.mask)
    h, w = prev.mask.shape
    lo = torch.tensor([x.min()/w, y.min()/h])
    hi = torch.tensor([(x.max()+1)/w, (y.max()+1)/h])
    pad = .08*(hi-lo)
    pts = (torch.stack([lo-pad, hi+pad])*image_size).clamp(0, image_size-1)
    return {"point_coords": pts[None].to(device),
            "point_labels": torch.tensor([[2, 3]], dtype=torch.int32, device=device)}


def flow_maps(previous, current, shape):
    """Backward sampling grid with forward-backward occlusion rejection."""
    def gray(frame):
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), shape[::-1],
                          interpolation=cv2.INTER_AREA)
    a, b = gray(previous), gray(current)
    def flow(x, y):
        return cv2.calcOpticalFlowFarneback(x, y, None, .5, 3, 15, 3, 5, 1.2, 0)
    forward, backward = flow(a, b), flow(b, a)
    y, x = np.indices(shape, dtype=np.float32)
    grid = np.stack([x, y], axis=-1) + backward
    check = cv2.remap(forward, grid, None, cv2.INTER_LINEAR)
    valid = ((grid >= 0) & (grid <= np.array(shape[::-1])-1)).all(-1)
    valid &= np.linalg.norm(check + backward, axis=-1) < 1.
    valid &= np.abs(cv2.remap(a, grid, None, cv2.INTER_LINEAR).astype(float)-b) < 30
    return grid, valid


def refine_boundary(z, prev, maps):
    """Read-only output refinement. Never change the memory or resurrect empty masks."""
    if not prev.visible or prev.q < .6 or z.max() <= 0:
        return z
    grid, valid = maps
    warped = cv2.remap(prev.mask.float().numpy(), grid, None, cv2.INTER_LINEAR)
    x = z.detach().float().cpu().numpy()
    mask = (x > 0).astype(np.uint8)
    if iou(mask.astype(bool), (warped > .5) & valid) < .35:
        return z
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    update = valid & (edge > 0) & (np.abs(x) < 1.)
    delta = np.where(update, .6*(2*warped-1), 0.)
    return z + torch.as_tensor(delta, device=z.device, dtype=z.dtype)


def slot_state(items):
    rows = []
    for a in items:
        phases = (items[-1].t-a.t) / torch.tensor([1., 4., 16., 64.])
        pair = [[float(a.pointer @ b.pointer), float(a.memory @ b.memory), iou(a.mask, b.mask)]
                for b in items]
        rows.append(torch.cat([phases.sin(), phases.cos(), torch.tensor([math.tanh(a.presence/5)]),
                               a.quality, a.box, a.pointer, a.memory, torch.tensor(pair).flatten()]))
    return torch.stack(rows)
