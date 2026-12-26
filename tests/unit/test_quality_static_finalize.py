"""Paired offline person review must never quietly accept incomplete checks."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.quality_static_finalize import (
    VERSIONS,
    WEIGHTS,
    apply,
    digest,
    local_background,
    person_overlap,
    prepare,
)


def test_matching_existing_background_requires_measured_drift_and_similar_pixels():
    rng = np.random.default_rng(270)
    ref = rng.integers(0, 180, size=(1080, 128, 3), dtype=np.uint8)
    current = np.roll(ref, -16, axis=1)
    camera = SimpleNamespace(index=1, frame=current, origin=ref, shift=(-14, 2), transform="identity")
    box = [20, 100, 84, 164]
    assert not local_background(camera, 1, box)
    camera.transform = "translation"
    same = local_background(camera, 1, box)
    assert same["matches_reference"] and same["local_shift"] == [-16, 0]
    current[120:150, 40:70] = [0, 255, 20]
    assert not local_background(camera, 1, box)["matches_reference"]
    camera.frame = np.roll(ref, -16, axis=1) + 50
    shifted = local_background(camera, 1, box)
    assert shifted["correlation"] > .99 and not shifted["matches_reference"]
    camera.frame.fill(120)
    assert not local_background(camera, 1, box)


def test_local_check_rejects_wrong_source_before_writing(tmp_path):
    args = pair(tmp_path)
    with pytest.raises(ValueError, match="local reference video"):
        apply(*args, video=args[1])
    assert not args[-1].exists()


def test_nearby_or_smaller_item_and_weak_person_are_retained():
    people = [[20, 0, 100, 300, .91, 0]]
    assert person_overlap([0, 0, 15, 40], people) is None
    assert person_overlap([20, 0, 40, 40], people) is None
    assert person_overlap([0, 0, 160, 300], people) is None
    assert person_overlap([20, 0, 100, 300], [[20, 0, 100, 300, .41, 0]]) is None
    assert person_overlap([20, 0, 100, 300], people)["covered"] == 1


def pair(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    outputs = {}
    for j, name in enumerate(VERSIONS):
        path = source / (name + ".jsonl")
        with path.open("w") as f:
            for i in range(3):
                row = dict(box=[100, 200, 240, 600], track=1, alert=i == j)
                f.write(json.dumps(dict(i=i, rows=[row])) + "\n")
        outputs[path.name] = digest(path)
    (source / "summary.json").write_text(json.dumps(dict(frames=3, source="src", outputs=outputs)))
    req, res = tmp_path / "req", tmp_path / "res"
    prepare(source, req)
    assert json.loads(req.read_bytes())["frames"] == [0, 1]
    record = dict(video_sha256="src", request=digest(req), weights=WEIGHTS, imgsz=960,
                  confidence=.25, gpu="test", frames={"0": [], "1": [[100, 200, 240, 600, .9, 0]]})
    res.write_text(json.dumps(record))
    return source, req, res, tmp_path / "reviewed"


def test_review_preserves_trace_and_audit(tmp_path):
    args = pair(tmp_path)
    apply(*args)
    source, _, _, dest = args
    report = json.loads((dest / "summary.json").read_bytes())
    assert report["reviewed_frames"] == 2
    assert len(report["blocked"]) == 1
    assert report["blocked"][0]["version"] == "experiment"
    assert report["blocked"][0]["check"]["iou"] == 1
    assert (source / "control.jsonl").read_bytes() != b""
    for name in VERSIONS:
        path = dest / (name + ".jsonl")
        assert digest(path) == report["outputs"][path.name]
        picked = [json.loads(line)["rows"][0] for line in path.read_bytes().splitlines()]
        assert len(picked) == 3
        assert sum(t["alert"] for t in picked) == int(name == "control")
    with pytest.raises(FileExistsError):
        apply(*args)


@pytest.mark.parametrize("change", [
    {"request": "other"}, {"gpu": ""}, {"video_sha256": "wrong"}, {"weights": "other"},
    {"frames": {"0": []}}, {"frames": {"0": [], "1": [[20, 0, 100, 300, .7, 2]]}},
])
def test_rejects_inconsistent_evidence(tmp_path, change):
    args = pair(tmp_path)
    path = args[2]
    path.write_text(json.dumps(json.loads(path.read_bytes()) | change))
    with pytest.raises(ValueError):
        apply(*args)


def test_rejects_changed_trace(tmp_path):
    args = pair(tmp_path)
    (args[0] / "experiment.jsonl").write_text("")
    with pytest.raises(ValueError, match="changed trace"):
        apply(*args)
