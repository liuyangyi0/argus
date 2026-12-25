"""Paired, label-independent glass inference on raw, grey and cropped video samples.

Usage: python scripts/compare_glass_material.py video labels.json output --weights DMS46_v1.pt
Supply the camera's own normalized glass map. Labels are used for scoring only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from argus.prefilter.dms_material import DMSMaterialSegmenter, majority_glass, refine_glass
from argus.prefilter.glass_regions import GlassRegions
from argus.prefilter.pane_detection import consensus, find_glass_candidates
from argus.validation.material_metrics import glass_mask, mask_metrics, pane_coverage


def _variant(a: np.ndarray, mode: str) -> np.ndarray:
    if mode == "center":
        h, w = a.shape[:2]
        return np.ascontiguousarray(a[h // 5 : h - h // 5, w // 5 : w - w // 5])
    if mode == "grey" and a.ndim == 3:
        return cv2.cvtColor(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return a


def _triple(cap, first, fps):
    indices = [first, first + round(fps / 2), first + round(fps)]
    if len(set(indices)) != 3 or not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
        raise ValueError("invalid sample positions")
    frames = []
    for index in range(first, indices[-1] + 1):
        ok, frame = cap.read()
        if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != index + 1:
            raise ValueError(f"missing sample frame {index}")
        if index in indices:
            frames.append(frame)
    if any(f.shape != frames[0].shape for f in frames):
        raise ValueError("size changed within one sample")
    return frames


def infer(frames, camera_id, model):
    """Both branches see identical pixels. No truth polygons, shape priors or camera tuning enter DMS."""
    shape = frames[0].shape
    start = time.perf_counter()
    regions = consensus(camera_id, shape[1::-1], [find_glass_candidates(f) for f in frames])
    classic = glass_mask(regions, shape)
    t = time.perf_counter()
    direct = majority_glass([model.glass(f) for f in frames])
    end = time.perf_counter()
    refined = refine_glass(direct, frames[-1])
    return {
        "geometry": (classic, t - start),
        "dms": (direct, end - t),
        "refined": (refined, time.perf_counter() - t),
    }


def _save(path, pixels):
    if not cv2.imwrite(str(path), pixels):
        raise OSError(f"cannot save {path}")


def compare(video: Path, labels: Path, output: Path, weights: Path, starts: list[int]):
    if not starts or min(starts) < 0 or len(set(starts)) != len(starts):
        raise ValueError("distinct nonnegative sample indices required")
    annotations = GlassRegions.load(labels)
    model = DMSMaterialSegmenter(weights)
    with video.open("rb") as f:
        source = hashlib.file_digest(f, "sha256").hexdigest()
    output.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    results = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps < 2:
            raise ValueError("video lacks a valid source frame rate")
        for first in starts:
            frames = _triple(cap, first, fps)
            reference = glass_mask(annotations, frames[0].shape)
            for variant in ("original", "grey", "center") if first == 0 else ("original",):
                inputs = [_variant(f, variant) for f in frames]
                predicted = infer(inputs, annotations.camera_id, model)
                truth = _variant(reference, variant)
                rec = dict(first=first, variant=variant, size=truth.shape[::-1])
                stem = f"{first}-{variant}"
                if first == 0:
                    _save(output / f"{stem}-source.jpg", inputs[-1])
                    _save(output / f"{stem}-truth.png", truth.astype(np.uint8) * 255)
                for method, (mask, elapsed) in predicted.items():
                    stats = mask_metrics(mask, truth)
                    stats.update(
                        seconds=elapsed, mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest()
                    )
                    if variant != "center":
                        stats["per_pane_recall"] = pane_coverage(mask, annotations)
                    rec[method] = stats
                    _save(output / f"{stem}-{method}.png", mask.astype(np.uint8) * 255)
                results.append(rec)
                print(
                    video.name,
                    first,
                    variant,
                    round(rec["geometry"]["iou"], 4),
                    round(rec["dms"]["iou"], 4),
                    flush=True,
                )
    finally:
        cap.release()
    data = dict(
        source=source,
        model=model.sha256,
        camera=annotations.camera_id,
        labels_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),
        fps=fps,
        samples=results,
    )
    (output / "metrics.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--starts", type=int, nargs="+", default=[0], help="First frame of each 1s sample"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    compare(args.video, args.labels, args.output, args.weights, args.starts)


if __name__ == "__main__":
    main()
