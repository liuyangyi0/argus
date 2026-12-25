"""Replay the normal clip through the new primary fast branch without regrading.

Every image is decoded and registered against the archived stream in order.
The detector's candidate rows and poses are fixed inputs. Record both proposal
sources before arbitration, not just the paths that would enter the grader.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import yaml

from argus.prefilter.fast_recovery import FastTrajectoryRecovery
from argus.prefilter.shadow_path import ShadowPath
from argus.prefilter.temporal_projectile import TemporalProjectile

if __package__:
    from .replay_normal_stream import CONFIG, FPS, FRAMES, SIZE, _capture
    from .review_appearance_replay import _registered
else:
    from replay_normal_stream import CONFIG, FPS, FRAMES, SIZE, _capture
    from review_appearance_replay import _registered


class _RecordedPath(ShadowPath):
    paths = None

    def observe(self, *args, **kwargs):
        self.paths = super().observe(*args, **kwargs)
        return self.paths


class _RecordedTemporal(TemporalProjectile):
    """Keep the pre-arbitration endpoint even when a native box has priority."""

    endpoint = None

    def observe(self, *args, **kwargs):
        self.endpoint = super().observe(*args, **kwargs)
        return self.endpoint


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inputs(diag, cold):
    if diag["outcome"] == "blocked":
        _require(diag["fast"] is None, "blocked frame has candidates")
        return None, "blocked"
    info = diag["fast"]
    reason = diag["reason"]
    _require(
        diag["outcome"] in ("normal", "alert")
        and info is not None
        and reason in ("", "global_motion"),
        "unsupported fast observation",
    )
    rows = info.get("review_candidates")
    if rows is None:
        _require(info["candidates"] == 0, "native detections missing review rows")
        if cold:
            _require(not reason and info["motion_fraction"] == 0, "unexpected cold start")
            return None, "warmup"
        # FastMotionDetector returns no review list for a global area veto
        # or a scene-spanning streak. Both retain pixels but forbid emission.
        _require(info["motion_fraction"] > 0, "unexplained missing review rows")
        return None, reason or "scene_streak"
    _require(
        not reason
        and isinstance(rows, list)
        and not cold
        and sum(r["selected"] for r in rows) == info["candidates"],
        "incomplete native selection",
    )
    return rows, "observed"


def _frames(cap, diagnostics, workers, shift):
    # Only the stateless registration is parallel. Future consumption, detector
    # updates and output are strictly ordered. Bound full-resolution BGR buffers.
    queue = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, diag in zip(range(FRAMES), diagnostics, strict=True):
            _require(diag["i"] == i and diag["part"] == "continuous", f"wrong frame at {i}")
            ok, frame = cap.read()
            _require(
                ok
                and frame.shape == (SIZE[1], SIZE[0], 3)
                and cap.get(cv2.CAP_PROP_POS_FRAMES) == i + 1,
                f"decode error at {i}",
            )
            if i == 0:
                reference = frame.copy()
            queue.append((diag, pool.submit(_registered, frame, reference, diag, shift)))
            if len(queue) >= workers * 2:
                row, job = queue.popleft()
                yield row, job.result()
        for row, job in queue:
            yield row, job.result()
        _require(not cap.grab(), "extra source frames")


def _replay(frames, output, threshold, stream):
    recovery = FastTrajectoryRecovery(threshold=threshold)
    weak = _RecordedPath(recover_partial=True)
    recovery.path = weak
    temporal = _RecordedTemporal(threshold)
    recovery.temporal = temporal
    cold = True
    counts = Counter(
        frames=0,
        candidates=0,
        selected=0,
        candidate_frames=0,
        weak_paths=0,
        temporal_paths=0,
        new_paths=0,
        archived_paths=0,
    )
    start = time.perf_counter()
    for d, frame in frames:
        i = d["i"]
        rows, state = _inputs(d, cold)
        cold = state == "blocked"
        _require((frame is None) == cold, f"registration mismatch at {i}")
        _require(not d["shadow"].startswith("error:"), f"archived peer error at {i}")
        weak.paths = []
        temporal.endpoint = None
        paths = recovery.observe(
            frame,
            rows,
            index=i,
            timestamp=i / FPS,
            global_motion=state in ("scene_streak", "global_motion"),
            stream=stream,
        )
        counts["frames"] += 1
        counts[state] += 1
        counts["candidate_frames"] += int(bool(rows))
        counts["candidates"] += len(rows or ())
        counts["selected"] += sum(c["selected"] for c in rows or ())
        counts["archived_paths"] += d["motion_extra"]
        counts["archived_temporal"] += len(d["recovery_paths"])
        counts["temporal_paths"] += int(temporal.endpoint is not None)
        counts["weak_paths"] += len(weak.paths)
        counts["new_paths"] += len(paths)
        print(
            json.dumps(
                dict(
                    i=i,
                    state=state,
                    candidates=len(rows or ()),
                    archived=d["motion_extra"],
                    temporal=temporal.endpoint,
                    weak=weak.paths,
                    paths=paths,
                ),
                allow_nan=False,
            ),
            file=output,
        )
        if (i + 1) % 1000 == 0 or i == 199:
            print(i + 1, round(time.perf_counter() - start, 1), dict(counts), flush=True)
    return counts


def check(video, archive, dest, workers=6):
    _require(1 <= workers <= 16, "invalid thread count")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    meta = json.loads((archive / "negfast.json").read_bytes())
    diag = archive / "negfast-diagnostics.jsonl"
    _require(
        meta["frames"] == FRAMES
        and meta["fps"] == FPS
        and meta["processed_size"] == list(SIZE)
        and meta["failures"] == 0
        and meta["temporal_recovery"]
        and _digest(video) == meta["source"]
        and _digest(CONFIG) == meta["config_sha256"],
        "invalid recording or configuration",
    )
    camera = next(
        c for c in yaml.safe_load(CONFIG.read_bytes())["cameras"] if c["camera_id"] == "c"
    )
    _require(not camera["zones"] and camera["alignment"]["enabled"], "unsupported preprocessing")
    shift = camera["alignment"]["max_shift_px"]
    threshold = camera["fast_motion"]["diff_threshold"]
    dest.mkdir(exist_ok=False, parents=True)
    cap = _capture(video)
    try:
        _require(
            cap.get(cv2.CAP_PROP_FRAME_COUNT) == FRAMES and cap.get(cv2.CAP_PROP_FPS) == FPS,
            "unexpected video duration",
        )
        with (
            diag.open(encoding="utf8") as raw,
            (dest / "frames.jsonl").open("x", encoding="utf8") as out,
        ):
            frames = _frames(cap, map(json.loads, raw), workers, shift)
            counts = _replay(frames, out, threshold, meta["source"])
    finally:
        cap.release()
    result = dict(
        source=meta["source"],
        config=meta["config_sha256"],
        diagnostics=_digest(diag),
        counts=counts,
        passed=counts["new_paths"] == 0 and counts["frames"] == FRAMES,
        release=False,
    )
    (dest / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["video", "archive", "dest"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    result = check(**vars(args))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
