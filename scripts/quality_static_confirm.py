"""Inspect proposed notices in the original frame before committing an event.

The full-rate extractor and ledger run first. This offline final stage uses the
same source pixels and a shared camera transform for both controls. It never
reads the ground truth, later frames, or a learned office reference bank.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .quality_static_features import digest
else:
    from quality_static_features import digest


def measure(frame, reference, box):
    x, y, r, b = box
    # Measure support inside the proposed footprint. Compare new edges with
    # the reference within two pixels to tolerate residual camera motion.
    region = np.s_[y:b, x:r]
    now = cv2.cvtColor(frame[region], cv2.COLOR_BGR2YCrCb)
    old = cv2.cvtColor(reference[region], cv2.COLOR_BGR2YCrCb)
    diff = cv2.absdiff(now, old)
    new_luma, old_luma = now[:, :, 0], old[:, :, 0]
    detail = cv2.Canny(new_luma, 50, 100)
    prior = cv2.Canny(old_luma, 50, 100)
    strong = (diff[:, :, 0] > 75) | (diff[:, :, 1:].max(axis=2) > 30)
    highlight = (old_luma >= 210) & (cv2.subtract(old_luma, new_luma) > 50)
    edge = ((detail > 0) & (cv2.dilate(prior, np.ones((5, 5), np.uint8)) == 0)
            & (cv2.dilate(diff[:, :, 0], np.ones((3, 3), np.uint8)) > 30))
    pad = max(8, min(24, min(r - x, b - y)))
    around = np.s_[max(0, y - pad):b + pad, max(0, x - pad):r + pad]
    changed = (cv2.absdiff(frame[around], reference[around]).max(axis=2) > 36)
    inside = np.count_nonzero(cv2.absdiff(frame[region], reference[region]).max(axis=2) > 36)
    surround = (np.count_nonzero(changed) - inside) / max(1, changed.size - strong.size)
    return dict(strong=float(strong.mean()), highlight=float(highlight.mean()),
                novel_edge=float(edge.mean()), local_std=float(new_luma.std()),
                surround_change=float(surround), prior_std=float(old_luma.std()))


def decision(stats, surface):
    # A darkened reflection can create a large difference while revealing
    # little new structure. Require independent evidence on reflective surfaces.
    edges, support = stats["novel_edge"], stats["strong"]
    if (surface != "ordinary" and stats["local_std"] < 40
            and (stats["highlight"] > .20
                 or stats["highlight"] > max(.05, .60 * support))):
        return "lost_highlight"
    if support < .05 and edges < .06:
        return "weak_change"
    if surface != "ordinary" and edges < .01 and stats["local_std"] < 20:
        return "flat_reflection"
    if (edges < .01 and stats["local_std"] < 10
            and (stats.get("surround_change", 0) > .30 or stats.get("prior_std", 0) > 25)):
        return "diffuse_occlusion"
    if stats.get("recent_motion", 0) > .10:
        return "moving_foreground"
    return "confirmed"


def registration(template, plane):
    """Validate camera motion against distributed keypoints before warping."""
    before, after = template.astype("uint8"), plane.astype("uint8")
    keys = cv2.goodFeaturesToTrack(before, 700, .01, 12, blockSize=7)
    if keys is None or len(keys) < 20:
        return None
    moved, valid, _ = cv2.calcOpticalFlowPyrLK(before, after, keys, None, winSize=(27, 27))
    ok = valid[:, 0] > 0
    if ok.sum() < 20:
        return None
    matrix, inliers = cv2.findHomography(2 * keys[ok], 2 * moved[ok], cv2.RANSAC, 2)
    if matrix is None or inliers.sum() < .60 * len(keys):
        return None
    supported = keys[ok][inliers.ravel() != 0]
    if cv2.contourArea(cv2.convexHull(supported)) < .30 * before.size:
        return None
    corners = np.float32([[[0, 0], [1920, 0], [1920, 1080], [0, 1080]]])
    projected = cv2.perspectiveTransform(corners, matrix)
    if not np.isfinite(projected).all() or np.linalg.norm(projected - corners, axis=2).max() > 32:
        return None
    return matrix


class Camera:
    def __init__(self, capture, expected):
        self.capture = capture
        if (not capture.isOpened() or capture.get(cv2.CAP_PROP_FRAME_COUNT) != expected
                or capture.get(cv2.CAP_PROP_FPS) != 30):
            raise ValueError("unexpected camera source")
        self.index = 0
        self.origin = self._read(0)
        self.window = cv2.createHanningWindow((960, 540), cv2.CV_32F)
        self.template = self._plane(self.origin)
        self.previous = None
        self._register(self.origin)

    def _read(self, index):
        if self.capture.get(cv2.CAP_PROP_POS_FRAMES) != index:
            if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError("failed to seek to the evidence frame")
        ok, frame = self.capture.read()
        if (not ok or frame.shape != (1080, 1920, 3)
                or self.capture.get(cv2.CAP_PROP_POS_FRAMES) != index + 1):
            raise ValueError(f"bad evidence frame {index}")
        return frame

    @staticmethod
    def _plane(frame):
        return cv2.cvtColor(cv2.resize(frame, (960, 540)), cv2.COLOR_BGR2GRAY).astype(np.float32)

    def _register(self, frame):
        self.frame = frame
        plane = self._plane(frame)
        (x, y), response = cv2.phaseCorrelate(self.template.copy(), plane.copy(), self.window)
        self.shift = (2 * x, 2 * y)
        self.response = response
        self.reference = self.origin
        self.overlap = None
        self.transform = "identity"
        delta = float(np.hypot(*self.shift))
        if response >= .5 and 1 <= delta <= 32:
            matrix = registration(self.template, plane)
            self.transform = "homography"
            if matrix is None:
                matrix = np.float64([[1, 0, 2 * x], [0, 1, 2 * y], [0, 0, 1]])
                self.transform = "translation"
            self.reference = cv2.warpPerspective(self.origin, matrix, (1920, 1080),
                                                 borderMode=cv2.BORDER_REPLICATE)
            self.overlap = cv2.warpPerspective(np.ones((1080, 1920), np.uint8), matrix,
                                               (1920, 1080), flags=cv2.INTER_NEAREST)

    def check(self, i, row):
        if i != self.index:
            self.previous = self._read(i - 15) if i >= 15 else None
            self._register(self._read(i))
            self.index = i
        stats = measure(self.frame, self.reference, row["box"])
        x, y, r, b = row["box"]
        coverage = float(self.overlap[y:b, x:r].mean()) if self.overlap is not None else 1.
        if self.previous is not None:
            patch = np.s_[max(0, y - 24):b + 24, max(0, x - 24):r + 24]
            delta = cv2.absdiff(self.frame[patch], self.previous[patch])
            stats["recent_motion"] = float((delta.max(axis=2) > 20).mean())
        verdict = decision(stats, row["surface"]) if coverage >= .8 else "outside_reference"
        return dict(**stats, shift=self.shift, response=self.response, coverage=coverage,
                    transform=self.transform, verdict=verdict)


def confirm(video, run, destination):
    """Recheck moving foreground while the same track persists. Never backdate."""
    cv2.setNumThreads(1)
    summary = json.loads((run / "summary.json").read_bytes())
    if summary["video"] != digest(video):
        raise ValueError("wrong verification video")
    paths = [run / "control.jsonl", run / "experiment.jsonl"]
    if [digest(p) for p in paths] != [summary["before_sha"], summary["after_sha"]]:
        raise ValueError("invalid proposal logs")
    destination.mkdir()
    counts = [Counter(), Counter()]
    pending = [{}, {}]
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        stack.callback(cap.release)
        camera = Camera(cap, summary["frames"])
        proposal = [stack.enter_context(p.open(encoding="utf8")) for p in paths]
        final = [stack.enter_context((destination / p.name).open("x")) for p in paths]
        audit = stack.enter_context((destination / "notices.jsonl").open("x"))
        for i, *pair in zip(range(summary["frames"]), *proposal, strict=True):
            for j, data in enumerate(pair):
                t = json.loads(data)
                if t["i"] != i:
                    raise ValueError("proposal frame mismatch")
                for row in t["rows"]:
                    key = row["track"]
                    if row["alert"] or (key in pending[j] and i >= pending[j][key]):
                        evidence = camera.check(i, row)
                        if evidence["verdict"] == "moving_foreground":
                            pending[j][key] = i + 15
                        else:
                            pending[j].pop(key, None)
                        counts[j][evidence["verdict"]] += 1
                        row["alert"] = evidence["verdict"] == "confirmed"
                        audit.write(json.dumps(dict(i=i, version=paths[j].stem, row=row,
                                                    check=evidence), allow_nan=False) + "\n")
                final[j].write(json.dumps(t, separators=(",", ":")) + "\n")
    evidence = dict(frames=summary["frames"], source=summary["video"], verifier=digest(Path(__file__)),
                    control=counts[0], experiment=counts[1],
                    outputs={p.name: digest(destination / p.name) for p in paths})
    (destination / "summary.json").write_text(json.dumps(evidence, indent=2), encoding="utf8")
    print("control", counts[0], "experiment", counts[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "run", "destination"):
        parser.add_argument(name, type=Path)
    confirm(**vars(parser.parse_args()))
