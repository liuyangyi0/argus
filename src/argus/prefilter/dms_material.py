"""Offline Apple DMS-46 inference. No camera, download or model swap side effects.

Model and category mapping: https://github.com/apple-aiml-research/ml-dms-dataset
The model emits dense 0-based indices in the 46-class subset, not taxonomy IDs.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import torch

DMS46_SHA256 = "4261c0d88922c48116c4f5c4d5a04f6be25077d5b6840b2ff7f0aa068b5d9421"
GLASS_CLASS = 18
WATER_CLASS = 39
CLASS_COUNT = 46
MODEL_LONG_SIDE = 512


def _prepare(bgr: np.ndarray) -> np.ndarray:
    if (
        not isinstance(bgr, np.ndarray)
        or bgr.ndim != 3
        or bgr.shape[2] != 3
        or bgr.dtype != np.uint8
        or not bgr.size
    ):
        raise ValueError("DMS requires a non-empty uint8 BGR image")
    h, w = bgr.shape[:2]
    scale = MODEL_LONG_SIDE / max(h, w)
    size = math.ceil(w * scale), math.ceil(h * scale)
    rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    image = np.array(rgb.resize(size, Image.Resampling.LANCZOS), dtype=np.float32)
    image -= np.asarray([123.675, 116.28, 103.53], dtype=np.float32)
    image /= np.asarray([58.395, 57.12, 57.375], dtype=np.float32)
    return image.transpose(2, 0, 1)[None].copy()


class DMSMaterialSegmenter:
    """CPU evaluator with pinned TorchScript weights. Run in an offline process."""

    def __init__(self, weights: str | Path):
        import torch

        with Path(weights).open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != DMS46_SHA256:
                raise ValueError("unexpected Apple DMS46_v1.pt checksum")
            source.seek(0)
            self._model: torch.jit.ScriptModule = torch.jit.load(source, map_location="cpu").eval()
        self.sha256 = digest

    def labels(self, bgr: np.ndarray) -> np.ndarray:
        """Return a uint8 material class at every input pixel."""
        import torch

        image = torch.from_numpy(_prepare(bgr))
        with torch.inference_mode():
            output = self._model(image)[0]
        if output.ndim != 4 or output.shape[:2] != (1, 1):
            raise ValueError("unexpected DMS label tensor shape")
        labels = output[0, 0].cpu().numpy()
        if (
            not labels.size
            or not np.isfinite(labels).all()
            or labels.min() < 0
            or labels.max() >= CLASS_COUNT
            or not np.equal(labels, labels.astype(np.uint8)).all()
        ):
            raise ValueError("invalid DMS labels")
        return cv2.resize(
            labels.astype(np.uint8), bgr.shape[1::-1], interpolation=cv2.INTER_NEAREST
        )

    def glass(self, bgr: np.ndarray) -> np.ndarray:
        return self.labels(bgr) == GLASS_CLASS


def majority_glass(masks: list[np.ndarray]) -> np.ndarray:
    """Vote per pixel, retaining holes, clipped surfaces and disconnected components."""
    if len(masks) != 3 or any(
        not isinstance(m, np.ndarray)
        or m.dtype != np.bool_
        or m.ndim != 2
        or not m.size
        or m.shape != masks[0].shape
        for m in masks
    ):
        raise ValueError("three equally sized boolean masks required")
    a, b, c = masks
    return (a & b) | ((a | b) & c)


def refine_glass(mask: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """Offline ablation. Use local image evidence only in a band around DMS edges.

    The foreground and background distributions are estimated from this frame.
    No cabinet dimensions, colour palette or hand-drawn examples are inputs.
    """
    if (
        not isinstance(mask, np.ndarray)
        or mask.dtype != np.bool_
        or mask.ndim != 2
        or not mask.size
        or not isinstance(frame, np.ndarray)
        or frame.shape != (*mask.shape, 3)
        or frame.dtype != np.uint8
    ):
        raise ValueError("expected a matched boolean mask and BGR image")
    h, w = mask.shape
    scale = min(1.0, MODEL_LONG_SIDE / max(w, h))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    binary = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    if min(np.count_nonzero(binary), np.count_nonzero(1 - binary)) < 5:
        return mask.copy()
    fg = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    bg = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)
    band = max(size) / 32
    if not np.any(fg > band) or not np.any(bg > band):
        return mask.copy()
    marks = np.where(fg > band, cv2.GC_FGD, np.where(bg > band, cv2.GC_BGD, binary + 2)).astype(
        np.uint8
    )
    image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    # Explicit seed for the offline worker's GrabCut colour initialization.
    cv2.setRNGSeed(0)
    cv2.grabCut(image, marks, None, None, None, 3, cv2.GC_INIT_WITH_MASK)
    return cv2.resize(marks & 1, (w, h), interpolation=cv2.INTER_NEAREST) != 0
