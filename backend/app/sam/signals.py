"""Per-object descriptors on CPU. No future frames, labels or external models."""
import math
from typing import Any, Optional

import cv2
import numpy as np
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass
import torch
import torch.nn.functional as F


def intersection_over_union(
    mask_a: torch.Tensor,
    mask_b: torch.Tensor,
) -> float:
    """Compute intersection-over-union for two boolean-style masks."""
    return float((mask_a & mask_b).sum()) / max(1, int((mask_a | mask_b).sum()))


@dataclass(config=ConfigDict(arbitrary_types_allowed=True))
class Item:
    """CPU-side descriptor of one object prediction at a frame."""

    frame_index: int = Field(description="原始视频帧序号")
    output: dict[str, Any] = Field(description="SAM 预测器的紧凑输出记录")
    mask: torch.Tensor = Field(description="当前帧的二值预测掩码")
    box: torch.Tensor = Field(description="目标面积占比与归一化包围盒")
    quality: torch.Tensor = Field(description="SAM 解码器质量分数")
    presence: float = Field(description="目标存在分数 logits")
    stability: float = Field(description="不同阈值掩码稳定性")
    pointer: torch.Tensor = Field(description="归一化的对象指针特征")
    memory: torch.Tensor = Field(description="归一化的记忆特征池化向量")
    appearance: torch.Tensor = Field(description="归一化的外观特征池化向量")
    samples: torch.Tensor = Field(description="稀疏采样点的归一化特征")
    coordinates: torch.Tensor = Field(description="采样点在特征网格上的坐标")
    rcms_quality: float = Field(
        description="RCMS 使用的高质量候选评分",
        default=0.0,
    )

    @property
    def visible(self) -> bool:
        """Return whether the object is considered visible on this frame."""
        return self.presence > 0 and self.box[0].item() > 0

    @property
    def quality_score(self) -> float:
        """Return the highest decoder quality score as a scalar."""
        return float(self.quality.max())


def pool_feature_map(
    feature_map: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Pool a feature map using spatial weights and L2-normalize the result."""
    pooled = (feature_map * weights[..., None]).sum((0, 1))
    return F.normalize(pooled, dim=0)


def describe(
    frame_index: int,
    output: dict[str, Any],
    quality: torch.Tensor,
    feature_maps: torch.Tensor,
) -> Item:
    """Build an Item descriptor from a predictor output and frame features."""
    presence = float(output["object_score_logits"].item())
    logits = output["pred_masks"][0, 0].float().cpu()
    mask = logits > 0
    y_coordinates, x_coordinates = torch.where(mask)
    box = torch.zeros(5)
    height, width = mask.shape
    if len(x_coordinates):
        box = torch.tensor(
            [
                len(x_coordinates) / (height * width),
                (x_coordinates.float().mean() + 0.5) / width,
                (y_coordinates.float().mean() + 0.5) / height,
                (x_coordinates.max() - x_coordinates.min() + 1) / width,
                (y_coordinates.max() - y_coordinates.min() + 1) / height,
            ]
        )
    memory_map = output["maskmem_features"][0].float().cpu().permute(1, 2, 0)
    if (
        memory_map.shape[:2] != feature_maps.shape[:2]
        or memory_map.size(-1) != 64
    ):
        raise ValueError("unexpected memory feature shape")
    weights = F.interpolate(
        mask.float()[None, None],
        size=memory_map.shape[:2],
        mode="area",
    )[0, 0]
    sampled_coordinates = torch.nonzero(weights > 0)
    if len(sampled_coordinates) > 16:
        sampled_coordinates = sampled_coordinates[
            torch.linspace(0, len(sampled_coordinates) - 1, 16).long()
        ]
    patches = feature_maps[
        sampled_coordinates[:, 0],
        sampled_coordinates[:, 1],
    ]
    pointer = output["obj_ptr"].detach().float().cpu().flatten()
    positive_logits = logits > 0
    maskness = (
        float(torch.sigmoid(logits[positive_logits]).mean())
        if bool(positive_logits.any())
        else 0.0
    )
    object_score = torch.sigmoid(output["object_score_logits"].float()).reshape(-1)[0]
    rcms_quality = float(object_score) * float(quality.max()) * maskness
    return Item(
        frame_index,
        output,
        mask,
        box,
        quality.float().cpu().flatten(),
        presence,
        intersection_over_union(logits > 1, logits > -1),
        F.normalize(pointer, dim=0),
        pool_feature_map(memory_map, weights),
        pool_feature_map(feature_maps, weights),
        F.normalize(patches, dim=-1),
        sampled_coordinates.float(),
        rcms_quality,
    )


def build_box_prompt(
    previous_item: Item,
    image_size: torch.Tensor,
    device: torch.device,
) -> Optional[dict[str, torch.Tensor]]:
    """Build SAM box corners with special point labels 2 and 3 in model pixels."""
    if (
        not previous_item.visible
        or previous_item.quality_score < 0.65
        or previous_item.stability < 0.55
    ):
        return None
    y_coordinates, x_coordinates = torch.where(previous_item.mask)
    height, width = previous_item.mask.shape
    lower_corner = torch.tensor(
        [x_coordinates.min() / width, y_coordinates.min() / height]
    )
    upper_corner = torch.tensor(
        [(x_coordinates.max() + 1) / width, (y_coordinates.max() + 1) / height]
    )
    padding = 0.08 * (upper_corner - lower_corner)
    point_coordinates = (
        torch.stack([lower_corner - padding, upper_corner + padding]) * image_size
    ).clamp(0, image_size - 1)
    return {
        "point_coords": point_coordinates[None].to(device),
        "point_labels": torch.tensor(
            [[2, 3]],
            dtype=torch.int32,
            device=device,
        ),
    }


def convert_to_gray(frame: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Convert an RGB frame to a resized grayscale image."""
    return cv2.resize(
        cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY),
        shape[::-1],
        interpolation=cv2.INTER_AREA,
    )


def calculate_optical_flow(first_image: np.ndarray, second_image: np.ndarray) -> np.ndarray:
    """Calculate dense Farneback optical flow between two grayscale frames."""
    return cv2.calcOpticalFlowFarneback(
        first_image,
        second_image,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0,
    )


def build_flow_maps(
    previous_frame: np.ndarray,
    current_frame: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Build backward sampling grid with forward-backward occlusion rejection."""
    previous_gray = convert_to_gray(previous_frame, shape)
    current_gray = convert_to_gray(current_frame, shape)
    forward_flow = calculate_optical_flow(previous_gray, current_gray)
    backward_flow = calculate_optical_flow(current_gray, previous_gray)
    y_coordinates, x_coordinates = np.indices(shape, dtype=np.float32)
    grid = np.stack([x_coordinates, y_coordinates], axis=-1) + backward_flow
    checked_flow = cv2.remap(forward_flow, grid, None, cv2.INTER_LINEAR)
    valid = ((grid >= 0) & (grid <= np.array(shape[::-1]) - 1)).all(-1)
    valid &= np.linalg.norm(checked_flow + backward_flow, axis=-1) < 1.0
    warped_previous = cv2.remap(
        previous_gray,
        grid,
        None,
        cv2.INTER_LINEAR,
    ).astype(float)
    valid &= np.abs(warped_previous - current_gray) < 30
    return grid, valid


def refine_boundary(
    logits: torch.Tensor,
    previous_item: Item,
    motion_maps: tuple[np.ndarray, np.ndarray],
) -> torch.Tensor:
    """Refine mask boundary read-only without changing memory or reviving masks."""
    if (
        not previous_item.visible
        or previous_item.quality_score < 0.6
        or logits.max() <= 0
    ):
        return logits
    grid, valid = motion_maps
    warped_mask = cv2.remap(
        previous_item.mask.float().numpy(),
        grid,
        None,
        cv2.INTER_LINEAR,
    )
    logits_array = logits.detach().float().cpu().numpy()
    mask = (logits_array > 0).astype(np.uint8)
    if (
        intersection_over_union(
            mask.astype(bool),
            (warped_mask > 0.5) & valid,
        )
        < 0.35
    ):
        return logits
    edge = cv2.morphologyEx(
        mask,
        cv2.MORPH_GRADIENT,
        np.ones((3, 3), np.uint8),
    )
    update = valid & (edge > 0) & (np.abs(logits_array) < 1.0)
    delta = np.where(update, 0.6 * (2 * warped_mask - 1), 0.0)
    return logits + torch.as_tensor(delta, device=logits.device, dtype=logits.dtype)


def build_slot_state(items: list[Item]) -> torch.Tensor:
    """Encode a sequence of object descriptors into numeric state rows."""
    rows = []
    for item in items:
        phases = (items[-1].frame_index - item.frame_index) / torch.tensor(
            [1.0, 4.0, 16.0, 64.0]
        )
        pair_features = [
            [
                float(item.pointer @ other.pointer),
                float(item.memory @ other.memory),
                intersection_over_union(item.mask, other.mask),
            ]
            for other in items
        ]
        rows.append(
            torch.cat(
                [
                    phases.sin(),
                    phases.cos(),
                    torch.tensor([math.tanh(item.presence / 5)]),
                    item.quality,
                    item.box,
                    item.pointer,
                    item.memory,
                    torch.tensor(pair_features).flatten(),
                ]
            )
        )
    return torch.stack(rows)
