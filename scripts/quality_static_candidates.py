"""Offline fixed-reference candidate evidence, without labels or event decisions.

The three lanes use luma, luma plus chroma, and native small-object contours.
Their coordinates are in the original image (x1, y1, x2, y2; upper ends
exclusive). Areas are contour areas in source pixels. Both means use the
filled contour at its working resolution, before blurring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _kernel(diameter):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))


def _signals(a, b):
    y, cr, cb = cv2.split(cv2.absdiff(a, b))
    return y, cv2.max(cr, cb)


def _ycc(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)


class FixedCandidates:
    def __init__(self, reference):
        self.ref = reference.copy()
        self.h, self.w = reference.shape[:2]
        scale = min(1.0, 960 / self.w)
        self.size = round(self.w * scale), max(1, round(self.h * scale))
        self.reference = self._small(reference)
        self.area_scale = self.w * self.h / (1920 * 1080)
        self.scale = self.area_scale**0.5
        self.k5 = _kernel(5)
        self.k3 = _kernel(3)

    def _small(self, frame):
        return _ycc(cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA))

    def _regions(self, raw, *, signals=None, frame=None):
        native = frame is not None
        opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, self.k3 if native else self.k5)
        mask = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self.k5)
        sx, sy = self.w / mask.shape[1], self.h / mask.shape[0]
        minimum = (60 if native else 250) * self.area_scale
        output = []
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in contours:
            area = cv2.contourArea(contour) * sx * sy
            if area < minimum or area > self.w * self.h * 0.2:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if native and max(w, h) > 90 * self.scale:
                continue
            roi = np.s_[y:y + h, x:x + w]
            if native:
                gray, color = _signals(_ycc(frame[roi]), _ycc(self.ref[roi]))
            else:
                gray, color = signals[0][roi], signals[1][roi]
            support = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(support, [contour], 0, 1, cv2.FILLED, offset=(-x, -y))
            output.append([
                round(x * sx), round(y * sy), round((x + w) * sx), round((y + h) * sy),
                round(area, 2), round(cv2.mean(gray, support)[0], 3),
                round(cv2.mean(color, support)[0], 3),
            ])
        return output

    def process(self, frame, i):
        if frame.shape != self.ref.shape or frame.dtype != np.uint8:
            raise ValueError(f"unexpected decoded image at {i}")
        signals = _signals(self._small(frame), self.reference)
        lum = cv2.compare(cv2.GaussianBlur(signals[0], (5, 5), 0), 28, cv2.CMP_GT)
        color = cv2.compare(cv2.GaussianBlur(signals[1], (5, 5), 0), 10, cv2.CMP_GT)
        b, g, r = cv2.split(cv2.absdiff(frame, self.ref))
        peak = cv2.max(cv2.max(b, g), r)
        detail = cv2.compare(cv2.GaussianBlur(peak, (3, 3), 0), 36, cv2.CMP_GT)
        return dict(i=i, g=self._regions(lum, signals=signals),
                    c=self._regions(cv2.bitwise_or(lum, color), signals=signals),
                    s=self._regions(detail, frame=frame))


def extract(source, destination, expected, fps, threads):
    if not __debug__ or expected <= 0 or not 0 < fps < 1000:
        raise ValueError("need valid source inventory and normal validation mode")
    report = destination.with_suffix(".json")
    if destination.suffix != ".jsonl" or report.exists() or destination.exists():
        raise ValueError("need fresh .jsonl and .json output paths")
    cv2.setNumThreads(threads)
    cv2.ocl.setUseOpenCL(False)
    state = source.stat()
    sha = _digest(source)
    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, threads])
    elapsed = time.monotonic
    started = elapsed()
    totals = dict.fromkeys("gcs", 0)
    peaks = totals.copy()
    try:
        if (not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) != expected
                or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 1e-5):
            raise ValueError("source differs from the declared inventory")
        with destination.open("x", encoding="ascii", newline="\n") as f:
            for i in range(expected):
                ok, frame = cap.read()
                if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != i + 1:
                    raise ValueError(f"failed to decode frame {i}")
                if i == 0:
                    detector = FixedCandidates(frame)
                    ref_sha = hashlib.sha256(frame).hexdigest()
                row = detector.process(frame, i)
                for k in totals:
                    totals[k] += len(row[k])
                    peaks[k] = max(peaks[k], len(row[k]))
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                if i == 0 or (i + 1) % 900 == 0:
                    f.flush()
                    print(source.name, i + 1, round(elapsed() - started, 2), totals, flush=True)
            if cap.read()[0]:
                raise ValueError("decoder continued beyond the expected frame count")
    finally:
        cap.release()
    if source.stat().st_mtime_ns != state.st_mtime_ns or source.stat().st_size != state.st_size:
        raise ValueError("source changed during replay")
    summary = dict(source=source.name, source_sha256=sha, video_sha256=sha, reference_frame=0,
                   reference_sha256=ref_sha, script_sha256=_digest(Path(__file__)),
                   output_sha256=_digest(destination), frames=expected, fps=fps,
                   width=detector.w, height=detector.h, sample_stride=1,
                   dropped=[], sampled=False, eof=True, complete=True, candidates=totals,
                   peak_candidates=peaks, opencv=cv2.__version__, threads=threads,
                   elapsed_s=round(elapsed() - started, 3))
    with report.open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--threads", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    extract(args.source, args.output, args.frames, args.fps, args.threads)


if __name__ == "__main__":
    main()
