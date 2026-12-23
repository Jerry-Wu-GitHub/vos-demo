"""SAM3 first-frame image segmentation for point, box, mask and text prompts."""
from contextlib import nullcontext
from pathlib import Path
from typing import Any, ContextManager

import numpy as np
from PIL import Image
import torch

from .model_manager import Sam3ImageBundle


def convert_to_numpy(value: Any) -> np.ndarray:
    """Convert a torch tensor or array-like value to a float numpy array."""
    if hasattr(value, "detach"):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def select_probability_mask(masks: Any, scores: Any) -> np.ndarray:
    """Return the binary mask with the highest score."""
    score_array = convert_to_numpy(scores).reshape(-1)
    if score_array.size == 0:
        raise ValueError("SAM3 did not return any mask")
    best_index = int(np.argmax(score_array))
    mask = convert_to_numpy(masks)[best_index]
    if mask.ndim == 3:
        mask = mask[0]
    return np.asarray(mask) > 0


def build_autocast_context() -> ContextManager[Any]:
    """Return a CUDA bfloat16 autocast context when CUDA is available."""
    if torch.cuda.is_available():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def clamp_point(
    point: list[float],
    width: int,
    height: int,
) -> tuple[float, float]:
    """Clamp a point prompt into valid image coordinates."""
    return (
        min(max(point[0], 0.0), width - 1.0),
        min(max(point[1], 0.0), height - 1.0),
    )


def clamp_box(
    box: list[float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Clamp a box prompt and normalize its corners into top-left/bottom-right order."""
    x_start, y_start, x_end, y_end = [float(value) for value in box]
    x_values = sorted(
        (
            min(max(x_start, 0.0), width - 1.0),
            min(max(x_end, 0.0), width - 1.0),
        )
    )
    y_values = sorted(
        (
            min(max(y_start, 0.0), height - 1.0),
            min(max(y_end, 0.0), height - 1.0),
        )
    )
    x_start, x_end = x_values
    y_start, y_end = y_values
    if x_end - x_start < 1 or y_end - y_start < 1:
        raise ValueError("box prompt is too small")
    return x_start, y_start, x_end, y_end


def segment_with_text_prompt(
    model: Any,
    processor: Any,
    state: dict[str, Any],
    prompt: dict[str, Any],
) -> np.ndarray:
    """Run SAM3 text-prompt segmentation on the first frame."""
    text = str(prompt.get("text", "")).strip()
    if not text:
        raise ValueError("natural language prompt is empty")
    state = processor.set_text_prompt(text, state)
    if len(state["scores"]) == 0:
        for threshold in (0.25, 0.1):
            state = processor.set_confidence_threshold(threshold, state)
            if len(state["scores"]) > 0:
                break
    if len(state["scores"]) == 0:
        raise ValueError("SAM3 未检测到匹配目标，请修改描述或改用其他提示方式")
    return select_probability_mask(state["masks"], state["scores"])


def segment_with_point_prompt(
    model: Any,
    state: dict[str, Any],
    prompt: dict[str, Any],
    width: int,
    height: int,
) -> np.ndarray:
    """Run SAM3 point-prompt segmentation on the first frame."""
    point = prompt.get("point")
    if not point or len(point) != 2:
        raise ValueError("point prompt requires [x, y]")
    x_coord, y_coord = clamp_point([float(point[0]), float(point[1])], width, height)
    masks, mask_scores, _ = model.predict_inst(
        state,
        point_coords=np.array([[x_coord, y_coord]], dtype=np.float32),
        point_labels=np.array([1], dtype=np.int32),
        multimask_output=True,
    )
    best_index = int(np.argmax(np.asarray(mask_scores))) if len(mask_scores) else 0
    return np.asarray(masks[best_index]) > 0


def segment_with_box_prompt(
    model: Any,
    state: dict[str, Any],
    prompt: dict[str, Any],
    width: int,
    height: int,
) -> np.ndarray:
    """Run SAM3 box-prompt segmentation on the first frame."""
    box = prompt.get("box")
    if not box or len(box) != 4:
        raise ValueError("box prompt requires [x0, y0, x1, y1]")
    x_start, y_start, x_end, y_end = clamp_box(box, width, height)
    masks, _, _ = model.predict_inst(
        state,
        box=np.array([[x_start, y_start, x_end, y_end]], dtype=np.float32),
        multimask_output=False,
    )
    return np.asarray(masks[0]) > 0


def segment_with_mask_prompt(
    model: Any,
    state: dict[str, Any],
    prompt: dict[str, Any],
    width: int,
    height: int,
) -> np.ndarray:
    """Run SAM3 mask-prompt segmentation on the first frame."""
    raw_mask = prompt.get("mask")
    if raw_mask is None:
        raise ValueError("mask prompt is missing")
    mask_prompt = np.asarray(raw_mask)
    if mask_prompt.shape != (height, width):
        raise ValueError("mask prompt resolution mismatch")
    if not bool((mask_prompt > 127).any()):
        raise ValueError("mask prompt is empty")
    small_image = Image.fromarray((mask_prompt > 127).astype(np.uint8) * 255)
    small_image = small_image.resize((288, 288), Image.NEAREST)
    binary_mask = np.asarray(small_image) > 127
    logits = np.where(binary_mask, 10.0, -10.0).astype(np.float32)
    masks, _, _ = model.predict_inst(
        state,
        mask_input=logits[None],
        multimask_output=False,
    )
    return np.asarray(masks[0]) > 0


def segment_first_frame(
    bundle: Sam3ImageBundle,
    image_path: Path | str,
    prompt: dict[str, Any],
) -> np.ndarray:
    """Segment the first frame with SAM3 using the requested prompt mode."""
    with build_autocast_context():
        return run_first_frame_segmentation(bundle, image_path, prompt)


def run_first_frame_segmentation(
    bundle: Sam3ImageBundle,
    image_path: Path | str,
    prompt: dict[str, Any],
) -> np.ndarray:
    """Execute SAM3 segmentation and normalize the resulting binary mask."""
    model = bundle.model
    processor = bundle.processor
    processor.confidence_threshold = 0.5
    mode = prompt.get("mode")

    with Image.open(image_path) as image:
        rgb_image = image.convert("RGB")
        width, height = rgb_image.size
        state = processor.set_image(rgb_image)

        if mode == "text":
            mask = segment_with_text_prompt(model, processor, state, prompt)
        elif mode == "point":
            mask = segment_with_point_prompt(model, state, prompt, width, height)
        elif mode == "box":
            mask = segment_with_box_prompt(model, state, prompt, width, height)
        elif mode == "mask":
            mask = segment_with_mask_prompt(model, state, prompt, width, height)
        else:
            raise ValueError(f"unsupported prompt mode: {mode}")

    if mask.shape != (height, width):
        resized_mask = Image.fromarray(mask.astype(np.uint8) * 255).resize(
            (width, height),
            Image.NEAREST,
        )
        mask = np.asarray(resized_mask) > 127
    if not bool(mask.any()):
        raise ValueError("SAM3 首帧分割结果为空，请调整提示")
    return mask.astype(np.uint8)
