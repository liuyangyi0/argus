"""Review person overlap and local background alignment, without reading labels."""
from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .quality_static_confirm import Camera
    from .quality_static_people import WEIGHTS, digest
    from .quality_static_score import _box, _iou
else:
    from quality_static_confirm import Camera
    from quality_static_people import WEIGHTS, digest
    from quality_static_score import _box, _iou

VERSIONS = ("control", "experiment")


def _read(source):
    meta = json.loads((source / "summary.json").read_bytes())
    if type(meta["frames"]) is not int or meta["frames"] < 1:
        raise ValueError("empty trace")
    for name in VERSIONS:
        path = source / (name + ".jsonl")
        if meta["outputs"][path.name] != digest(path):
            raise ValueError("changed trace")
    return meta


def _trace(source, name, count):
    with (source / (name + ".jsonl")).open("rb") as stream:
        for i, data in zip(range(count), stream, strict=True):
            frame = json.loads(data)
            if type(frame["i"]) is not int or frame["i"] != i:
                raise ValueError("wrong frame sequence")
            if any(type(row["alert"]) is not bool or not _box(row["box"]) for row in frame["rows"]):
                raise ValueError("invalid proposal")
            yield frame


def prepare(source, request):
    meta = _read(source)
    frames = {t["i"] for name in VERSIONS for t in _trace(source, name, meta["frames"])
              if any(row["alert"] for row in t["rows"])}
    with request.open("x", encoding="utf8") as f:
        json.dump(dict(video_sha256=meta["source"], frames=sorted(frames)), f)


def person_overlap(box, people):
    """A tiny item on or near a person should not disappear just because a person is present."""
    for person in people:
        bbox, confidence = person[:4], person[4]
        if confidence < .5:
            continue
        x, y, r, b = box
        width = max(0, min(r, bbox[2]) - max(x, bbox[0]))
        height = max(0, min(b, bbox[3]) - max(y, bbox[1]))
        covered = width * height / ((r - x) * (b - y))
        iou = _iou(box, bbox)
        if covered >= .6 and iou >= .4:
            return dict(person=bbox, confidence=confidence, covered=covered, iou=iou)
    return None


def local_background(camera, i, box):
    """Check for residual parallax only after a measured change of camera pose."""
    if i != camera.index:
        camera._register(camera._read(i))
        camera.index = i
    if camera.transform == "identity":
        return {}
    x, y, r, b = box
    dx, dy = map(round, camera.shift)
    # Bound the residual search to 0.5% of image height around the measured shift.
    h, w = camera.origin.shape[:2]
    radius = round(h * .005)
    left, top = max(0, x - dx - radius), max(0, y - dy - radius)
    right, bottom = min(w, r - dx + radius), min(h, b - dy + radius)
    if right - left < r - x or bottom - top < b - y:
        return {}
    target = camera.frame[y:b, x:r]
    search = camera.origin[top:bottom, left:right]
    if cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).std() < 10:
        return {}
    scores = cv2.matchTemplate(search, target, cv2.TM_CCOEFF_NORMED)
    _, corr, _, (u, v) = cv2.minMaxLoc(scores)
    before = search[v:v + b - y, u:u + r - x]
    delta = cv2.absdiff(before, target).max(axis=2)
    median = float(np.median(delta))
    changed = float((delta > 30).mean())
    # Check the whole footprint as well as correlation. A new coloured item
    # against a sharp shelf edge can otherwise inherit the edge's high score.
    same = corr >= .90 and median <= 10 and changed <= .05
    return dict(local_shift=[x - left - u, y - top - v], correlation=corr,
                median_error=median, changed=changed, matches_reference=same)


def apply(source, request, response, destination, video=None):
    meta = _read(source)
    req = json.loads(request.read_bytes())
    res = json.loads(response.read_bytes())
    frames = req["frames"]
    if not (meta["source"] == req["video_sha256"] == res["video_sha256"]
            and res["request"] == digest(request) and res["weights"] == WEIGHTS
            and res["gpu"] and res["imgsz"] == 960 and res["confidence"] == .25
            and all(type(i) is int and 0 <= i < meta["frames"] for i in frames)
            and frames == sorted(set(frames)) and set(res["frames"]) == set(map(str, frames))):
        raise ValueError("wrong recording, model or review coverage")
    for people in res["frames"].values():
        if not isinstance(people, list) or not all(
            len(p) == 6 and _box(p[:4]) and .25 <= p[4] <= 1 and p[5] == 0 for p in people
        ):
            raise ValueError("invalid detector output")
    if video is not None and digest(video) != meta["source"]:
        raise ValueError("wrong local reference video")
    seen, blocked = set(), []
    destination.mkdir()
    with ExitStack() as stack:
        camera = None
        if video is not None and frames:
            cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
            stack.callback(cap.release)
            camera = Camera(cap, meta["frames"])
        audit = stack.enter_context((destination / "notices.jsonl").open("x", encoding="utf8"))
        for name in VERSIONS:
            target = stack.enter_context((destination / (name + ".jsonl")).open("x", encoding="utf8"))
            for t in _trace(source, name, meta["frames"]):
                i = t["i"]
                for row in t["rows"]:
                    if not row["alert"]:
                        continue
                    if str(i) not in res["frames"]:
                        raise ValueError("missing notice frame")
                    seen.add(i)
                    overlap = person_overlap(row["box"], res["frames"][str(i)])
                    local = local_background(camera, i, row["box"]) if camera else {}
                    verdict = "person" if overlap else "confirmed"
                    if not overlap and local.get("matches_reference"):
                        verdict = "registered_background"
                    row["alert"] = verdict == "confirmed"
                    check = dict(verdict=verdict, **(overlap or {}), **local)
                    event = dict(i=i, version=name, row=row, check=check)
                    if not row["alert"]:
                        blocked.append(event)
                    audit.write(json.dumps(event, allow_nan=False) + "\n")
                target.write(json.dumps(t, separators=(",", ":"), allow_nan=False) + "\n")
    if seen != set(frames):
        raise ValueError("additional review frames")
    summary = dict(frames=meta["frames"], source=meta["source"], inputs=meta["outputs"],
                   verifier=digest(Path(__file__)), response=digest(response),
                   reviewed_frames=len(seen), gpu=res["gpu"], blocked=blocked, local_check=video is not None,
                   outputs={p.name: digest(p) for p in destination.glob("*.jsonl")})
    (destination / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(destination, len(seen), "frames reviewed,", len(blocked), "notices withheld")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for func, parameters in [(prepare, ("source", "request")),
                             (apply, ("source", "request", "response", "destination"))]:
        cmd = commands.add_parser(func.__name__)
        cmd.set_defaults(func=func)
        for parameter in parameters:
            cmd.add_argument(parameter, type=Path)
        if func is apply:
            cmd.add_argument("--video", type=Path)
    kwargs = vars(parser.parse_args())
    kwargs.pop("func")(**kwargs)
