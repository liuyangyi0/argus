"""Re-check registered static candidate pixels without changing the archived streams."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import cache
from pathlib import Path

import cv2

from argus.validation.reflection_review import _registered_frame
from argus.validation.replay_static import _samples
from argus.validation.static_recovery import StaticRecovery


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _reader(cap, reference, row):
    @cache
    def read():
        index = row["i"]
        pos = round(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if index - pos > 90:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError(f"Cannot seek to frame {index}")
        else:
            for _ in range(pos, index):
                if not cap.grab():
                    raise ValueError(f"Short video before frame {index}")
        ok, raw = cap.read()
        if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != index + 1:
            raise ValueError(f"Failed to read frame {index}")
        h = row["H"]
        guard = dict(geometry_normalization_applied=h is not None, homography=h)
        frame = _registered_frame(raw, reference, {"scene_guard": guard})
        if frame is None:
            raise ValueError(f"Invalid scene geometry at frame {index}")
        return frame

    return read


def run(archive, corpus, key):
    root = archive / "improvement/static"
    root.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((archive / f"alignment/{key}.done.json").read_text())["baseline"]
    source = corpus / baseline["video"]
    digest = _digest(source)
    if digest != baseline["source_sha256_prechecked"]:
        raise ValueError(f"Source video mismatch for {key}")
    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    frames = baseline["frames"]
    samples = rows = proposals = 0
    output = root / f"{key}.jsonl"
    temp = output.with_suffix(".tmp")
    try:
        if (
            not cap.isOpened()
            or cap.get(cv2.CAP_PROP_FPS) != 30
            or cap.get(cv2.CAP_PROP_FRAME_COUNT) != frames
        ):
            raise ValueError("Expected 30 fps video")
        # Read the same two pre-checked empty references as the original probe.
        # Both precede the first scored sample and are independent of the targets.
        second = 1800 if key == "negstatic" else 2700
        ok, ref = cap.read()
        if not ok or not cap.set(cv2.CAP_PROP_POS_FRAMES, second):
            raise ValueError(f"Cannot load empty reference for {key}")
        ok, alternate = cap.read()
        if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != second + 1:
            raise ValueError(f"Cannot load alternate empty reference for {key}")
        reviewer = StaticRecovery(ref, alternate, step=6, fps=30)
        with temp.open("w", encoding="utf-8") as stream:
            for i, row, observed, extra in _samples(archive, key, frames):
                samples += 1
                retained = [p["b"] for p in observed if p["normal"] and not p["matches_background"]]
                compact = [p["bbox"] for p in extra if p["kind"] == "compact"]
                usable = row["scene"] in ("stable", "alignable") and row["state"] != "global_change"
                hits = reviewer.observe(
                    i,
                    usable=usable,
                    retained=retained,
                    compact=compact,
                    read_registered=_reader(cap, ref, row),
                )
                if hits:
                    rows += 1
                    proposals += len(hits)
                    stream.write(json.dumps(dict(i=i, proposals=hits)) + "\n")
    finally:
        cap.release()
    temp.replace(output)
    meta = dict(
        version=1,
        source_sha256=digest,
        output_sha256=_digest(output),
        frames=frames,
        samples=samples,
        rows=rows,
        proposals=proposals,
    )
    (root / f"{key}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(key, meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path("data/regression"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    for name in ("static", "negstatic"):
        run(args.archive, args.corpus, name)
