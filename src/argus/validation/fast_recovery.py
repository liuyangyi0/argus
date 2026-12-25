"""Offline, causal local-motion review of Phase 1 constant-rate recordings.

The original motion detector can block a large object as global motion. A
separate observer reads raw pixels including blocked frames. Annotations are
never inputs to this module. The live detector and its vetoes are unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import deque
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from argus.validation.spatial_review import _box

_SCHEMA = "argus.local-motion-review.v1"


def _components(image: np.ndarray, previous: list[np.ndarray]) -> list[tuple]:
    """Retain compact changes present against each of three past views."""
    change = cv2.absdiff(image, previous[0])
    for earlier in previous[1:]:
        cv2.min(change, cv2.absdiff(image, earlier), change)
    mask = cv2.threshold(change, 18, 255, cv2.THRESH_BINARY)[1]
    if cv2.countNonZero(mask) > mask.size * 0.08:
        return []
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    total = cv2.countNonZero(mask)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        # Require a dominant, connected patch. Scattered reflections,
        # whole-frame changes and long edge residuals are poor evidence.
        if area < 64 or area < 0.40 * total or area < 0.20 * w * h:
            continue
        if max(w, h) > 100 or max(w, h) > 14 * min(w, h):
            continue
        # Ignore thin fringe pixels when enclosing a blurred foreground patch.
        ys, xs = np.where(labels[y : y + h, x : x + w] == label)
        left, right = np.percentile(xs, [3, 97])
        top, bottom = np.percentile(ys, [3, 97])
        box = [
            4 * int(x + left),
            4 * int(y + top),
            4 * (int(x) + math.ceil(right) + 1),
            4 * (int(y) + math.ceil(bottom) + 1),
        ]
        candidates.append((box, area / total))
    return candidates


def _center(box):
    x, y, u, v = box
    return (x + u) / 2, (y + v) / 2, (u - x) * (v - y)


def _consistent(boxes: list, dt: int, du: int) -> bool:
    (x, y, a), (p, q, b), (u, v, c) = map(_center, boxes)
    vx, vy = (p - x) / dt, (q - y) / dt
    wx, wy = (u - p) / du, (v - q) / du
    m, n = math.hypot(vx, vy), math.hypot(wx, wy)
    # Same speed range as TrajectoryShadow, in pixels/frame at 30 fps.
    return (
        48 <= min(m, n)
        and max(m, n) < 240
        and 0.5 < m / n < 2
        and vx * wx + vy * wy > 0.8 * m * n
        and max(a, b, c) < 4 * min(a, b, c)
    )


def _paths(i: int, history: dict, blocked: set[int]) -> list[dict]:
    """A blocked interval always requires three consistent raw observations."""
    if not history.get(i):
        return []
    for dt, du in ((1, 1), (2, 1), (1, 2), (2, 2)):
        ids = [i - dt - du, i - du, i]
        choices = []
        for points in product(*(history.get(j, ()) for j in ids)):
            boxes = [point[0] for point in points]
            if _consistent(boxes, dt, du):
                choices.append(dict(kind="local_triple", frame_ids=ids, boxes=boxes))
        if choices:
            return choices if len(choices) == 1 else []
    # For a short unobstructed streak require two isolated, dominant patches
    # moving at least twice the minimum speed. Never use this to lift a veto.
    if i in blocked or i - 1 in blocked:
        return []
    for (a, f), (b, g) in product(history.get(i - 1, ()), history[i]):
        if min(f, g) < 0.85:
            continue
        x, y, u = _center(a)
        p, q, v = _center(b)
        if 96 <= math.hypot(p - x, q - y) < 240 and max(u, v) < 3 * min(u, v):
            return [dict(kind="local_pair", frame_ids=[i - 1, i], boxes=[a, b])]
    return []


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _file(archive: Path, key: str) -> Path:
    return archive / "improvement" / "fast" / f"{key}.recovery.json"


def _inventory(archive: Path, key: str) -> tuple[dict, dict]:
    meta = json.loads((archive / f"{key}.done.json").read_text(encoding="utf8"))
    return meta, {
        "schema_version": _SCHEMA,
        "frames": meta["frames"],
        "fps": meta["nominal_fps"],
        "source_sha256": meta["source_sha256_prechecked"],
        "motion_sha256": _sha(archive / f"{key}.jsonl"),
    }


def _motion_windows(archive: Path, key: str, frames: int) -> tuple[set[int], set[int]]:
    blocked, selected = set(), set()
    with (archive / f"{key}.jsonl").open(encoding="utf8") as f:
        for i, line in zip(range(frames), f, strict=True):
            row = json.loads(line)
            if row["i"] != i or row["state"] not in (
                "excluded",
                "start_or_gap",
                "compared",
                "global_motion",
            ):
                raise ValueError(f"Wrong archived frame {i}")
            if row["state"] == "global_motion":
                blocked.add(i)
            # Use the same per-frame motion trigger on positive and negative
            # clips. Neither label files nor future motion select a frame.
            if i >= 6 and row["state"] != "excluded" and row["fraction"] >= 0.001:
                selected.add(i)
    return blocked, selected


def load_recovery(archive: Path, key: str, frames: int, fps: float) -> dict:
    data = json.loads(_file(archive, key).read_text(encoding="utf8"))
    _, expected = _inventory(archive, key)
    if (
        fps != 30
        or data["fps"] != fps
        or data["frames"] != frames
        or any(data[k] != v for k, v in expected.items())
    ):
        raise ValueError("Mismatched local motion review")
    blocked, selected = _motion_windows(archive, key, frames)
    if data["measured_frames"] != len(selected) or data["global_motion_frames"] != len(blocked):
        raise ValueError("Incomplete local motion review")
    paths = {}
    for path in data["paths"]:
        ids, boxes = path["frame_ids"], path["boxes"]
        length = {"local_pair": 2, "local_triple": 3}.get(path["kind"])
        if (
            len(ids) != length
            or len(boxes) != length
            or any(type(i) is not int or i not in selected for i in ids)
            or (length == 2 and blocked.intersection(ids))
            or any(not 1 <= b - a <= length - 1 for a, b in zip(ids, ids[1:]))
            or any(not _box(box) or box[2] > 1920 or box[3] > 1080 for box in boxes)
            or ids[-1] in paths
        ):
            raise ValueError("Invalid recovered path")
        paths[ids[-1]] = {**path, "bbox": boxes[-1]}
    return paths


def _measure(source: Path, frames: int, selected: set[int]):
    """Seek between distant windows and decode six prior frames per observation."""
    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if (
            not cap.isOpened()
            or cap.get(cv2.CAP_PROP_FPS) != 30
            or cap.get(cv2.CAP_PROP_FRAME_COUNT) != frames
        ):
            raise ValueError("Expected full 30 fps source")
        previous = -100
        images = deque(maxlen=7)
        for i in sorted({j for t in selected for j in range(t - 6, t + 1)}):
            if i - previous > 70:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, i):
                    raise ValueError(f"Seek failed at frame {i}")
            else:
                for _ in range(previous + 1, i):
                    if not cap.grab():
                        raise ValueError("Early end of video")
            ok, frame = cap.read()
            if (
                not ok
                or frame.shape != (1080, 1920, 3)
                or cap.get(cv2.CAP_PROP_POS_FRAMES) != i + 1
            ):
                raise ValueError(f"Invalid source frame {i}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            images.append(cv2.resize(gray, (480, 270), interpolation=cv2.INTER_AREA))
            previous = i
            if i in selected:
                yield i, _components(images[-1], [images[-3], images[-5], images[-7]])
    finally:
        cap.release()


def recover(archive: Path, video_root: Path, key: str) -> None:
    meta, record = _inventory(archive, key)
    source = video_root / meta["video"]
    if record["fps"] != 30 or meta["stride"] != 1 or _sha(source) != record["source_sha256"]:
        raise ValueError("Expected matching 30 fps source and every motion record")
    blocked, selected = _motion_windows(archive, key, record["frames"])
    history = dict(_measure(source, record["frames"], selected))
    paths = [p for i in history for p in _paths(i, history, blocked)]
    if _sha(source) != record["source_sha256"] or _inventory(archive, key)[1] != record:
        raise ValueError("Source artifacts changed during local motion review")
    record.update(paths=paths, measured_frames=len(history), global_motion_frames=len(blocked))
    target = _file(archive, key)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, allow_nan=False)
    if not target.exists() or target.read_text(encoding="utf8") != text:
        temp = target.with_suffix(".json.tmp")
        temp.write_text(text, encoding="utf8")
        temp.replace(target)
    print(key, len(history), "measured frames,", len(paths), "paths", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--video-root", type=Path, default=Path("data/regression"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for key in ("fast", "negfast"):
        recover(args.archive, args.video_root, key)


if __name__ == "__main__":
    main()
