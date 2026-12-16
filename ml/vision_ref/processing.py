from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class Letterbox:
    scale: float
    pad_x: int
    pad_y: int
    width: int  # resized image size inside the square
    height: int


def letterbox_geometry(src_w: int, src_h: int, size: int) -> Letterbox:
    # Same rounding as the TypeScript version: half up for the size, floor for the padding.
    scale = min(size / src_w, size / src_h)
    w, h = math.floor(src_w * scale + 0.5), math.floor(src_h * scale + 0.5)
    return Letterbox(scale, (size - w) // 2, (size - h) // 2, w, h)


def to_chw(rgb: np.ndarray, mean, std) -> np.ndarray:
    """HWC uint8 -> 1x3xHxW float32, scaled to [0,1] then normalised."""
    x = rgb.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def preprocess_letterbox(img: Image.Image, size: int, pad: int = 114) -> tuple[np.ndarray, Letterbox]:
    g = letterbox_geometry(img.width, img.height, size)
    canvas = Image.new("RGB", (size, size), (pad, pad, pad))
    canvas.paste(img.convert("RGB").resize((g.width, g.height), Image.BILINEAR), (g.pad_x, g.pad_y))
    return to_chw(np.asarray(canvas), [0, 0, 0], [1, 1, 1]), g


def center_crop_box(src_w: int, src_h: int, resize: int = 256, crop: int = 224) -> tuple[float, float, float, float]:
    """Source rectangle (x, y, w, h) that torchvision's Resize(256)+CenterCrop(224) keeps."""
    scale = resize / min(src_w, src_h)
    side = crop / scale
    return (src_w - side) / 2, (src_h - side) / 2, side, side


def preprocess_classification(img: Image.Image, size: int, mean, std) -> np.ndarray:
    x, y, w, h = center_crop_box(img.width, img.height, crop=size)
    crop = img.convert("RGB").resize((size, size), Image.BILINEAR, box=(x, y, x + w, y + h))
    return to_chw(np.asarray(crop), mean, std)


def preprocess_stretch(img: Image.Image, width: int, height: int, mean, std) -> np.ndarray:
    return to_chw(np.asarray(img.convert("RGB").resize((width, height), Image.BILINEAR)), mean, std)


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max())
    return e / e.sum()


def topk(logits: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
    p = softmax(logits.astype(np.float64))
    idx = np.argsort(-p)[:k]
    return [(int(i), float(p[i])) for i in idx]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def decode_yolo(output: np.ndarray, g: Letterbox, src_w: int, src_h: int, conf: float = 0.25, iou_thr: float = 0.7):
    """[1, 4+C, N] -> list of (x1, y1, x2, y2, score, class) in source pixels, class-wise NMS."""
    pred = output[0].T  # N x (4+C)
    scores = pred[:, 4:]
    cls = scores.argmax(1)
    best = scores[np.arange(len(cls)), cls]
    keep = best >= conf
    boxes = []
    for (cx, cy, w, h), s, c in zip(pred[keep, :4], best[keep], cls[keep]):
        x1 = (cx - w / 2 - g.pad_x) / g.scale
        y1 = (cy - h / 2 - g.pad_y) / g.scale
        x2 = (cx + w / 2 - g.pad_x) / g.scale
        y2 = (cy + h / 2 - g.pad_y) / g.scale
        boxes.append(
            (
                float(np.clip(x1, 0, src_w)),
                float(np.clip(y1, 0, src_h)),
                float(np.clip(x2, 0, src_w)),
                float(np.clip(y2, 0, src_h)),
                float(s),
                int(c),
            )
        )
    boxes.sort(key=lambda b: -b[4])
    kept: list = []
    for b in boxes:
        if all(k[5] != b[5] or iou(k, b) <= iou_thr for k in kept):
            kept.append(b)
    return kept


def segmentation_areas(logits: np.ndarray) -> dict[int, float]:
    """[1, C, H, W] -> share of pixels per class (argmax)."""
    labels = logits[0].argmax(0)
    counts = np.bincount(labels.ravel(), minlength=logits.shape[1])
    total = labels.size
    return {int(c): float(n / total) for c, n in enumerate(counts) if n}
