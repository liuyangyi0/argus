"""Opt-in acceleration for already-grayscale, translation-only phase alignment."""

from __future__ import annotations

import math

import cv2
import numpy as np


def _near_half_step(offset: float, extent: int) -> bool:
    # warpAffine rounds a coordinate per row. When adding the row number
    # erases low bits near a half-integer, rows can select different kernels.
    scaled = offset * 1024
    return abs(scaled - math.floor(scaled) - 0.5) <= 2 * math.ulp((extent + abs(offset)) * 1024)


def translate_frame(
    frame: np.ndarray, dx: float, dy: float, *, fast_gray: bool = False,
) -> np.ndarray:
    """Sample at (x + dx, y + dy). Retain OpenCV for general input and rounding edges."""
    h, w = frame.shape[:2]
    ipp = getattr(cv2, "ipp", None)
    if not (
        fast_gray and frame.ndim == 2 and frame.dtype == np.uint8
        and 0 < min(h, w) and max(h, w) < 32767
        and abs(dx) < w and abs(dy) < h
        and not _near_half_step(dx, w) and not _near_half_step(dy, h)
        and hasattr(ipp, "useIPP_NotExact") and not ipp.useIPP_NotExact()
    ):
        return cv2.warpAffine(
            frame, np.float64([[1.0, 0.0, -dx], [0.0, 1.0, -dy]]), (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )

    # All interior coordinates share a single 2x2 bilinear kernel. Match
    # OpenCV's 10-bit linear coordinates followed by its 5-bit phase grid.
    x, fx = divmod((round(dx * 1024) + 16) // 32, 32)
    y, fy = divmod((round(dy * 1024) + 16) // 32, 32)
    if not (x or y or fx or fy):
        return frame.copy()
    padded = cv2.copyMakeBorder(
        frame, max(0, -y), max(0, y + 1), max(0, -x), max(0, x + 1),
        cv2.BORDER_REPLICATE | cv2.BORDER_ISOLATED,
    )
    x0, y0 = max(x, 0), max(y, 0)
    crop = padded[y0:y0 + h + 1, x0:x0 + w + 1]
    kernel = np.array(
        [[(32 - fy) * (32 - fx), (32 - fy) * fx], [fy * (32 - fx), fy * fx]],
        dtype=np.float32,
    ) / 1024
    # Values are multiples of 1/1024. A half-step bias rounds exact .5 up,
    # without pushing the next lower representable grid point across .5.
    filtered = cv2.filter2D(
        crop, -1, kernel, anchor=(0, 0), delta=1 / 2048, borderType=cv2.BORDER_REPLICATE,
    )
    return filtered[:h, :w].copy()
