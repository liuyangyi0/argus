"""Two offline static lanes on the same full-frame CUDA features.

Both variants compare against the clip's first frame. The control takes only
broad luminance components. The experiment also accepts chroma-supported and
native small components. Neither detector has access to labels or intervals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .quality_static_features import digest
else:
    from quality_static_features import digest

WIDTH, HEIGHT = 1920, 1080
FPS = 30
ENCODER = "03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000"


def _read(path):
    return json.loads(path.read_bytes())


def _checked(value, message):
    if not value:
        raise ValueError(message)


def features(path, inputs):
    meta = _read(path / "complete.json")
    n = inputs["frames"]
    _checked(type(n) is int and n > 0 and inputs["width"] == WIDTH and inputs["height"] == HEIGHT
             and inputs["fps"] == FPS and inputs["reference_frame"] == 0
             and inputs["dropped"] == [] and inputs["sample_stride"] == 1
             and inputs["complete"] is True and inputs["eof"] is True and inputs["sampled"] is False,
             "expected full 1080p 30 Hz candidate trace")
    _checked(meta["source"] == inputs["video_sha256"] and meta["reference"] == 0
             and meta["encoder"] == "wide_resnet50_2.layer2" and meta["weight_sha"] == ENCODER
             and meta["grid"] == [45, 80] and meta["frames"] == meta["cuda_frames"] == n
             and meta["eof"] is True and meta["sampled"] is False and meta["gpu"]
             and meta["batch"] > 0 and meta["cuda_batches"] == math.ceil(n / meta["batch"]),
             "feature source or CUDA coverage mismatch")
    data = path / "cnn.u8"
    _checked(data.stat().st_size == n * 3600 and digest(data) == meta["sha256"],
             "damaged feature cache")
    return np.memmap(data, dtype=np.uint8, mode="r", shape=(n, 45, 80))


def mask_manifest(path):
    return path / ("model.json" if (path / "model.json").exists() else "fast.json")


def material(path, source):
    m = _read(mask_manifest(path))
    origin = m.get("source") or _read(path / "verified.json")["source"]
    _checked(origin == source, "mask from another recording")
    coarse = path / "coarse-glass.png"
    if not coarse.exists():
        coarse = path / "coarse.png"

    def integral(file, key):
        img = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
        _checked(img is not None and img.shape == (HEIGHT, WIDTH), "invalid mask size")
        binary = (img > 0).astype(np.uint8)
        regions = m["regions"] if "regions" in m else m["glass_regions"]
        _checked(hashlib.sha256(binary).hexdigest() == regions[key], "wrong mask digest")
        return cv2.integral(binary)

    fine = integral(path / "startup-glass.png", "mask_sha256")
    rough = integral(coarse, "coarse_mask_sha256")

    @lru_cache(maxsize=32768)
    def route(box):
        x, y, r, b = box
        area = (b - y) * (r - x)

        def fraction(a):
            return int(a[b, r] - a[y, r] - a[b, x] + a[y, x]) / area

        f, c = fraction(fine), fraction(rough)
        if min(f, c) >= .90:
            return "glass"
        return "boundary" if max(f, c) >= .10 else "ordinary"

    return route


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def overlap(a, b):
    x = min(a[2], b[2]) - max(a[0], b[0])
    if x <= 0:
        return 0
    return x * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    common = overlap(a, b)
    return common / (area(a) + area(b) - common) if common else 0.0


@dataclass(frozen=True)
class Observation:
    box: tuple
    lane: str
    surface: str
    contrast: float
    chroma: float
    peak: int
    mean: float


def proposal(c, lane, grid, route):
    x, y, r, b, size, gray, chroma = c
    box = (x, y, r, b)
    _checked(0 <= x < r <= WIDTH and 0 <= y < b <= HEIGHT and size > 0
             and 0 <= gray <= 255 and 0 <= chroma <= 255, "invalid contour")
    # An enclosing rectangle spanning a large fraction of the entire view
    # can survive the component area test on partial occlusions.
    if area(box) > WIDTH * HEIGHT * .2:
        return None
    if lane == "s":
        if (min(r - x, b - y) < 10 or size < 90 or size / area(box) < .14
                or (gray < 50 and chroma < 18)):
            return None
    elif size < 1000 or (gray < 48 and (lane == "g" or chroma < 12)):
        return None
    # Each feature cell covers 24 source pixels. A small localized change
    # needs stronger appearance support than a large connected component.
    patch = grid[y // 24:(b + 23) // 24, x // 24:(r + 23) // 24]
    surface = route(box)
    peak = int(patch.max())
    if peak < (100 if surface != "ordinary" else 80):
        return None
    mean = float(patch.mean())
    if mean < (50 if lane == "s" else 40):
        return None
    # A peak on one side of a tiny glass contour can come from a specular
    # edge in the next cell. Require support across the candidate footprint.
    if lane == "s" and surface != "ordinary" and mean < max(75, .65 * peak):
        return None
    return Observation(box, lane, surface, gray, chroma, peak, round(mean, 2))


def suppress(parts):
    # Prefer a connected silhouette over an enclosed support fragment. No
    # rectangular union across disjoint objects, including on glass.
    result = []
    for obs in sorted(parts, key=lambda p: area(p.box), reverse=True):
        if not any(overlap(obs.box, p.box) > .65 * area(obs.box) for p in result):
            result.append(obs)
    return result


@dataclass
class Track:
    key: int
    anchor: tuple
    last: int
    samples: deque = field(default_factory=deque)
    sent: bool = False

    def observe(self, index, obs):
        # Keep the original anchor while accumulating votes to avoid linking
        # a moving reflection to itself through a chain of small motions.
        if not self.sent and iou(obs.box, self.anchor) < .60:
            self.samples.clear()
            self.anchor = obs.box
        self.last = index
        self.samples.append((index, obs.surface != "ordinary"))
        while self.samples[0][0] <= index - 3 * FPS:
            self.samples.popleft()
        glass = any(value for _, value in self.samples)
        required = (2.5 if glass else 2) * FPS
        fire = not self.sent and len(self.samples) >= required
        self.sent |= fire
        return dict(track=self.key, box=obs.box, alert=fire, surface=obs.surface, lane=obs.lane,
                    votes=len(self.samples), peak=obs.peak, mean=obs.mean,
                    luma=obs.contrast, chroma=obs.chroma)


class Ledger:
    def __init__(self):
        self.counter = 0
        self.live = {}

    def advance(self, index, observations):
        self.live = {k: t for k, t in self.live.items() if index - t.last <= 2 * FPS}
        rows = []
        for item in suppress(observations):
            best = .30
            track = None
            for prior in self.live.values():
                if prior.last == index:
                    continue
                score = iou(prior.anchor, item.box)
                # Keep a previously confirmed track through a temporary
                # split of its silhouette. Do not let fragments accumulate
                # votes or move the confirmed anchor.
                if (prior.sent and area(item.box) >= .20 * area(prior.anchor)
                        and overlap(prior.anchor, item.box) > .65 * area(item.box)):
                    score += 1
                if score > best:
                    track, best = prior, score
            if track is None:
                self.counter += 1
                track = Track(self.counter, item.box, index)
                self.live[self.counter] = track
            rows.append(track.observe(index, item))
        return rows


def replay(candidates, cache, masks, output):
    inputs = _read(candidates.with_suffix(".json"))
    _checked(digest(candidates) == inputs["output_sha256"], "candidate digest mismatch")
    grid = features(cache, inputs)
    route = material(masks, inputs["video_sha256"])
    output.mkdir()
    old, new = Ledger(), Ledger()
    counts = Counter()
    with (candidates.open(encoding="utf8") as data,
          (output / "control.jsonl").open("x") as before,
          (output / "experiment.jsonl").open("x") as after):
        for i, (line, frame) in enumerate(zip(data, grid, strict=True)):
            item = json.loads(line)
            _checked(item["i"] == i, "missing or reordered frames")
            result = {}
            for lane in "gcs":
                result[lane] = [p for c in item[lane] if (p := proposal(c, lane, frame, route))]
                counts[lane] += len(result[lane])
            baseline = result["g"]
            both = result["c"] + baseline + result["s"]
            for tag, track, items, stream in (("control", old, baseline, before),
                                               ("experiment", new, both, after)):
                rows = track.advance(i, items)
                stream.write(json.dumps(dict(i=i, rows=rows), separators=(",", ":")) + "\n")
                counts[tag] += sum(r["alert"] for r in rows)
            if (i + 1) % 6000 == 0:
                print("frames", i + 1, counts, flush=True)
    summary = dict(frames=len(grid), counts=counts, video=inputs["video_sha256"],
                   before_sha=digest(output / "control.jsonl"),
                   after_sha=digest(output / "experiment.jsonl"),
                   features=_read(cache / "complete.json"), detector=digest(Path(__file__)),
                   candidates=inputs["output_sha256"], masks=digest(mask_manifest(masks)))
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("done", len(grid), counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("candidates", "cache", "masks", "output"):
        parser.add_argument(key, type=Path)
    replay(**vars(parser.parse_args()))
