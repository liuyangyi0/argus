"""Recompute per-box reflection evidence from the two fixed Phase 1 recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from argus.anomaly.reflection_shadow import compare_candidate
from argus.validation.replay_static import _samples
from argus.validation.replay_video import sha256


def _observations(archive, key, baseline, source):
    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
    frames = baseline["frames"]
    second = 1800 if key == "negstatic" else 2700
    try:
        if (
            not cap.isOpened()
            or cap.get(cv2.CAP_PROP_FPS) != 30
            or cap.get(cv2.CAP_PROP_FRAME_COUNT) != frames
        ):
            raise ValueError("Expected complete 30 fps clip")
        ok, reference = cap.read()
        if not ok or reference.shape != (1080, 1920, 3):
            raise ValueError("Invalid primary reference")
        pos = 0
        background = None
        footprint = np.ones(reference.shape[:2], dtype=np.uint8)
        for i, row, observed, _ in _samples(archive, key, frames):
            while pos < i:
                pos += 1
                if not cap.grab():
                    raise ValueError(f"Cannot decode frame {pos}")
                if pos == second:
                    ok, background = cap.retrieve()
                    if not ok or np.array_equal(background, reference):
                        raise ValueError("Missing alternate empty reference")
            if not observed:
                continue
            ok, raw = cap.retrieve()
            if not ok or background is None or cap.get(cv2.CAP_PROP_POS_FRAMES) != i + 1:
                raise ValueError(f"Missing sample at frame {i}")
            for candidate in observed:
                # Crop exactly as in the original archive, including extra edge context.
                left, top, right, bottom = candidate["b"]
                pad = max(3, round(max(right - left, bottom - top) * 0.15))
                x, y = max(0, left - pad), max(0, top - pad)
                u, v = min(1920, right + pad), min(1080, bottom + pad)
                ref = reference[y:v, x:u]
                if row["H"] is None:
                    patch = raw[y:v, x:u]
                else:
                    matrix = np.float64([[1, 0, -x], [0, 1, -y], [0, 0, 1]]) @ row["H"]
                    shape = u - x, v - y
                    patch = cv2.warpPerspective(raw, matrix, shape, borderMode=cv2.BORDER_REPLICATE)
                    valid = cv2.warpPerspective(footprint, matrix, shape, flags=cv2.INTER_NEAREST)
                    patch[valid == 0] = ref[valid == 0]
                bounds = left - x, top - y, right - x, bottom - y
                yield candidate, (patch, ref, background[y:v, x:u]), bounds
    finally:
        cap.release()


def review(archive, key, digest, observations):
    folder = archive / "improvement/reflection"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{key}.jsonl"
    temp = output.with_suffix(".tmp")
    rows = 0
    with temp.open("w", encoding="utf8") as target:
        for candidate, images, bounds in observations:
            evidence = compare_candidate(*images, bounds)
            # Data provenance matters more than matching the previous decision.
            # These photometry measurements must be reproduced before using a new rule.
            for field in ("primary_difference", "outside_range_mean", "largest_residual_area_px"):
                if candidate[field] != evidence[field]:
                    raise ValueError(f"Different {field} at frame {candidate['i']}")
            data = {k: candidate[k] for k in ("i", "t", "b")}
            target.write(json.dumps({**data, **evidence}, allow_nan=False) + "\n")
            rows += 1
    temp.replace(output)
    meta = dict(version=1, source_sha256=digest, output_sha256=sha256(output), rows=rows)
    output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(key, rows, "reflection evidence rows verified", flush=True)


def run(archive: Path, corpus: Path, key: str):
    meta = json.loads((archive / f"alignment/{key}.done.json").read_text(encoding="utf8"))
    baseline = meta["baseline"]
    source = corpus / baseline["video"]
    digest = sha256(source)
    if digest != baseline["source_sha256_prechecked"]:
        raise ValueError("Source mismatch")
    review(archive, key, digest, _observations(archive, key, baseline, source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path("data/regression"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    for key in ("negstatic", "static"):
        run(args.archive, args.corpus, key)
