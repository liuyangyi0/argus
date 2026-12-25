"""Guard the 34 active-warmup deadlines, including all ten newly matched passes."""

import json

import pytest

import test_fast_pass_regression as original
import test_material_pass_regression as material
from scripts import check_all_pass_regression as gate
from scripts import check_fast_pass_regression as fast
from scripts import check_material_pass_regression as previous

raw_trace = original.trace
glass_trace = material.controls


@pytest.fixture
def complete_trace(raw_trace):
    for key, frame in json.loads(gate.BASELINE.read_bytes())["first_match"].items():
        material._hit(raw_trace, key, frame)
    return raw_trace


def test_frozen_matches_include_earlier_hits_and_keep_prior_gates(complete_trace, tmp_path):
    original._save(tmp_path, complete_trace)
    result = gate.check_all_replay(tmp_path / "fast-new.jsonl")
    assert result["passed"] and result["required"] == result["matched"] == 34
    assert not result["unmatched"] and not result["gained"]
    assert result["minimum_iou"] == fast.MIN_IOU
    old = previous.check_material_replay(tmp_path)
    assert old["passed"] and old["required"] == 24 and len(old["gained"]) == 10
    assert fast.check_replay(tmp_path)["required"] == 23
    assert (
        sum(r["baseline"] is not None and r["first_match"] < r["baseline"] for r in old["passes"])
        == 8
    )
    assert all(r["baseline"] == r["first_match"] for r in result["passes"])


@pytest.mark.parametrize(
    "key,frame",
    [
        ("F01-1", 2761),
        ("F03-1", 6600),
        ("F03-2", 6888),
        ("F07-1", 14413),
        ("F07-2", 14495),
        ("F07-3", 14596),
        ("F08-2", 16536),
        ("F09-2", 18728),
        ("F10-1", 20277),
        ("F10-3", 20389),
    ],
)
def test_each_new_hit_is_independently_required(complete_trace, tmp_path, key, frame):
    complete_trace[2][frame]["alerts"] = []
    original._save(tmp_path, complete_trace)
    (tmp_path / "regression.json").write_text('{"passed":true,"matched":34}', encoding="utf-8")
    result = gate.check_all_replay(tmp_path)
    assert not result["passed"] and result["lost"] == [key] and result["matched"] == 33
    assert previous.check_material_replay(tmp_path)["passed"]


@pytest.mark.parametrize("key,first,later", [("F01-2", 2909, 2910), ("F08-2", 16536, 16538)])
def test_matched_but_later_is_a_regression(complete_trace, tmp_path, key, first, later):
    complete_trace[2][first]["alerts"] = []
    material._hit(complete_trace, key, later)
    original._save(tmp_path, complete_trace)
    result = gate.check_all_replay(tmp_path)
    assert result["matched"] == 34 and result["late"] == [key] and not result["passed"]
    assert previous.check_material_replay(tmp_path)["passed"]


def test_unlabelled_neighbour_does_not_rescue_a_bad_box(complete_trace, tmp_path):
    logs = complete_trace[2]
    logs[16536]["alerts"][0]["boxes"] = [[0, 0, 50, 50]]
    logs[16537]["alerts"] = [original._alarm(16537, [884, 404, 908, 484])]
    original._save(tmp_path, complete_trace)
    assert gate.check_all_replay(tmp_path)["lost"] == ["F08-2"]


def test_earlier_hit_passes_but_delayed_glare_fails_combined_gate(
    complete_trace, glass_trace, tmp_path
):
    material._hit(complete_trace, "F08-2", 16535)
    original._save(tmp_path, complete_trace)
    out = tmp_path / "report.json"
    args = [str(tmp_path), "--negative", str(glass_trace), "--output", str(out)]
    assert gate.main(args) == 0
    report = json.loads(out.read_bytes())
    assert report["passed"] and report["negative"]["fast_alerts"] == 0
    assert next(r for r in report["passes"] if r["id"] == "F08-2")["first_match"] == 16535
    path = glass_trace / "10462/negfast-new.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    next(row for row in rows if row["i"] == 10465)["alerts"] = [dict(type="projectile")]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert gate.main(args) == 1
    failed = json.loads(out.read_bytes())
    assert not failed["passed"] and failed["negative"]["alert_frames"] == [10465]


@pytest.mark.parametrize(
    "fault", ["source", "missing", "unknown", "unlabelled", "weaker", "invalid"]
)
def test_broken_or_weaker_baseline_cannot_pass(complete_trace, tmp_path, monkeypatch, fault):
    original._save(tmp_path, complete_trace)
    baseline = json.loads(gate.BASELINE.read_bytes())
    deadlines = baseline["first_match"]
    if fault == "source":
        baseline["source"] = "wrong clip"
    elif fault == "missing":
        del deadlines["F08-2"]
    elif fault == "unknown":
        deadlines["F99-1"] = deadlines.pop("F08-2")
    elif fault == "unlabelled":
        deadlines["F08-2"] = 16537
    elif fault == "weaker":
        deadlines["F05-2"] = 10770
    else:
        deadlines["F05-2"] = True
    monkeypatch.setattr(gate, "BASELINE", tmp_path / "bad.json")
    gate.BASELINE.write_text(json.dumps(baseline), encoding="utf-8")
    assert gate.main([str(tmp_path)]) == 2
