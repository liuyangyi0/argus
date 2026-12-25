"""Causal pre-roll for a segmented replay. No frames from the scored burst."""

import math

import cv2


def prime_video_lighting(cap, main, shadow, start: int, fps: float, *, primary=None) -> list[int]:
    """Seed from a fixed grid in the preceding two minutes and seek back to start."""
    history = shadow.stationary.lighting
    reference = main._scene_guard_reference_frame
    if reference is None or not math.isfinite(fps) or fps <= 0 or start < 0:
        raise ValueError("missing scene reference or invalid lighting pre-roll")
    history.reset()
    if primary is not None:
        primary.reset()
    step = math.ceil(history.interval * fps)
    first = max(0, math.ceil(start - history.horizon * fps))
    accepted = []
    for index in range(((first + step - 1) // step) * step, start - step + 1, step):
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError(f"lighting pre-roll seek failed at {index}")
        ok, image = cap.read()
        if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != index + 1:
            raise ValueError(f"cannot read lighting pre-roll frame {index}")
        recorded = history.record(image, reference, index / fps)
        if primary is not None and primary.record(image, reference, index / fps) != recorded:
            raise ValueError("primary and shadow rejected different lighting samples")
        if recorded:
            accepted.append(index)
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
        raise ValueError(f"cannot seek back to frame {start}")
    return accepted
