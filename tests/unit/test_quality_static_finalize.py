"""Paired offline person review must never quietly accept incomplete checks."""
import json

import pytest

from scripts.quality_static_finalize import WEIGHTS, VERSIONS, apply, digest, person_overlap, prepare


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
