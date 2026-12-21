"""SAM3 first-frame image segmentation for point / box / mask / text prompts."""
from contextlib import nullcontext

import numpy as np
from PIL import Image
import torch


def _to_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def _as_probability_mask(masks, scores):
    scores_arr = _to_numpy(scores).reshape(-1)
    if scores_arr.size == 0:
        raise ValueError("SAM3 did not return any mask")
    best = int(np.argmax(scores_arr))
    mask = _to_numpy(masks)[best]
    if mask.ndim == 3:
        mask = mask[0]
    return np.asarray(mask) > 0


def segment_first_frame(bundle, image_path, prompt):
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if torch.cuda.is_available()
        else nullcontext()
    )
    with amp:
        return _segment_first_frame(bundle, image_path, prompt)


def _segment_first_frame(bundle, image_path, prompt):
    model = bundle.model
    processor = bundle.processor
    processor.confidence_threshold = 0.5
    mode = prompt.get("mode")

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        width, height = image.size
        state = processor.set_image(image)

        if mode == "text":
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
            mask = _as_probability_mask(state["masks"], state["scores"])
        elif mode == "point":
            point = prompt.get("point")
            if not point or len(point) != 2:
                raise ValueError("point prompt requires [x, y]")
            x, y = float(point[0]), float(point[1])
            x = min(max(x, 0.0), width - 1.0)
            y = min(max(y, 0.0), height - 1.0)
            masks, ious, _ = model.predict_inst(
                state,
                point_coords=np.array([[x, y]], dtype=np.float32),
                point_labels=np.array([1], dtype=np.int32),
                multimask_output=True,
            )
            best = int(np.argmax(np.asarray(ious))) if len(ious) else 0
            mask = np.asarray(masks[best]) > 0
        elif mode == "box":
            box = prompt.get("box")
            if not box or len(box) != 4:
                raise ValueError("box prompt requires [x0, y0, x1, y1]")
            x0, y0, x1, y1 = [float(v) for v in box]
            x0, x1 = sorted((min(max(x0, 0.0), width - 1.0), min(max(x1, 0.0), width - 1.0)))
            y0, y1 = sorted((min(max(y0, 0.0), height - 1.0), min(max(y1, 0.0), height - 1.0)))
            if x1 - x0 < 1 or y1 - y0 < 1:
                raise ValueError("box prompt is too small")
            masks, ious, _ = model.predict_inst(
                state,
                box=np.array([[x0, y0, x1, y1]], dtype=np.float32),
                multimask_output=False,
            )
            mask = np.asarray(masks[0]) > 0
        elif mode == "mask":
            raw = prompt.get("mask")
            if raw is None:
                raise ValueError("mask prompt is missing")
            mask_prompt = np.asarray(raw)
            if mask_prompt.shape != (height, width):
                raise ValueError("mask prompt resolution mismatch")
            if not bool((mask_prompt > 127).any()):
                raise ValueError("mask prompt is empty")
            small = Image.fromarray((mask_prompt > 127).astype(np.uint8) * 255)
            small = small.resize((288, 288), Image.NEAREST)
            binary = np.asarray(small) > 127
            logits = np.where(binary, 10.0, -10.0).astype(np.float32)
            masks, ious, _ = model.predict_inst(
                state,
                mask_input=logits[None],
                multimask_output=False,
            )
            mask = np.asarray(masks[0]) > 0
        else:
            raise ValueError(f"unsupported prompt mode: {mode}")

    if mask.shape != (height, width):
        mask = np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize((width, height), Image.NEAREST)
        ) > 127
    if not bool(mask.any()):
        raise ValueError("SAM3 首帧分割结果为空，请调整提示")
    return mask.astype(np.uint8)
