"""Keep material replay deadlines independent of the original 23-hit gate."""

import json

import pytest

import test_fast_pass_regression as original
from scripts import check_fast_pass_regression as fast
from scripts import check_material_pass_regression as gate

raw_trace = original.trace


def _hit(trace, key, frame):
    item = next(item for item in trace[3] if item["id"] == key)
    trace[2][frame]["alerts"] = [original._alarm(frame, item["boxes_by_frame"][str(frame)])]


@pytest.fixture
def material_trace(raw_trace):
    deadlines = json.loads(gate.BASELINE.read_bytes())["first_match"]
    for key, frame in deadlines.items():
        _hit(raw_trace, key, frame)
    return raw_trace


def test_24_hits_are_recomputed_without_changing_the_original_gate(material_trace, tmp_path):
    original._save(tmp_path, material_trace)
    before = fast.check_replay(tmp_path)
    assert before["required"] == 23 and before["gained"] == ["F05-2"]
    report = gate.check_material_replay(tmp_path / "fast-new.jsonl")
    assert report["passed"] and report["required"] == report["matched"] == 24
    assert report["minimum_iou"] == before["minimum_iou"]
    assert len(report["retained"]) == 24 and not report["gained"]
    expected = {"F05-2": 10769, "F01-2": 2910, "F02-3": 5126, "F10-6": 20725}
    assert {r["id"]: r["baseline"] for r in report["passes"] if r["id"] in expected} == expected
    assert fast.check_replay(tmp_path) == before


@pytest.mark.parametrize("invalid", ["missing", "misplaced", "blocked"])
def test_extra_hit_cannot_replace_a_lost_material_hit(material_trace, tmp_path, invalid):
    _, diag, logs, _ = material_trace
    if invalid == "missing":
        logs[10769]["alerts"] = []
    elif invalid == "misplaced":
        logs[10769]["alerts"][0]["boxes"] = [[0, 0, 10, 10]]
    else:
        diag[10769]["reason"] = "global_motion"
    _hit(material_trace, "F01-1", 2758)
    original._save(tmp_path, material_trace)
    (tmp_path / "regression.json").write_text('{"passed":true}', encoding="utf-8")
    report = gate.check_material_replay(tmp_path)
    assert report["matched"] == 24 and not report["passed"]
    assert report["lost"] == ["F05-2"] and report["gained"] == ["F01-1"]
    assert gate.main([str(tmp_path)]) == 1


@pytest.mark.parametrize(("key", "old", "new"), [("F05-2", 10769, 10770), ("F01-2", 2910, 2911)])
def test_later_hits_fail_even_when_original_gate_passes(material_trace, tmp_path, key, old, new):
    material_trace[2][old]["alerts"] = []
    _hit(material_trace, key, new)
    original._save(tmp_path, material_trace)
    assert fast.check_replay(tmp_path)["passed"]
    report = gate.check_material_replay(tmp_path)
    assert report["matched"] == 24 and not report["passed"]
    assert report["late"] == [key] and report["lost"] == []


def test_early_hit_and_another_pass_are_valid(material_trace, tmp_path):
    _hit(material_trace, "F05-2", 10768)
    _hit(material_trace, "F01-1", 2758)
    original._save(tmp_path, material_trace)
    out = tmp_path / "material.json"
    assert gate.main([str(tmp_path), "--output", str(out)]) == 0
    report = json.loads(out.read_bytes())
    assert report["passed"] and report["gained"] == ["F01-1"] and report["matched"] == 25
    assert next(r for r in report["passes"] if r["id"] == "F05-2")["first_match"] == 10768


@pytest.mark.parametrize("fault", ["source", "missing", "unlabelled", "late", "replaced"])
def test_invalid_baseline_fails_closed(material_trace, tmp_path, monkeypatch, fault):
    original._save(tmp_path, material_trace)
    baseline = json.loads(gate.BASELINE.read_bytes())
    deadlines = baseline["first_match"]
    if fault == "source":
        baseline["source"] = "different"
    elif fault == "missing":
        del deadlines["F05-2"]
    elif fault == "unlabelled":
        deadlines["F05-2"] = 10773
    elif fault == "late":
        deadlines["F01-2"] = 2912
    else:
        del deadlines["F02-1"]
        deadlines["F01-1"] = 2758
    monkeypatch.setattr(gate, "BASELINE", tmp_path / "corrupt.json")
    gate.BASELINE.write_text(json.dumps(baseline), encoding="utf-8")
    assert gate.main([str(tmp_path)]) == 2


@pytest.fixture
def controls(tmp_path):
    root = tmp_path / "controls"
    frozen = json.loads(gate.CONTROLS.read_bytes())
    for site, w in frozen["windows"].items():
        folder = root / site
        folder.mkdir(parents=True)
        diag, alerts = [], []
        skips = {i: why for why, a, b in w["skips"] for i in range(a, b + 1)}
        selected = {i for a, b in w["selected"] for i in range(a, b + 1)}
        for name, lo, hi in w["ranges"]:
            for i in range(lo, hi + 1):
                box = w["controls"].get(str(i), [40, 40, 60, 60])
                candidates = [dict(bbox=box, selected=True)] if i in selected else []
                diag.append(
                    dict(
                        i=i,
                        part=name,
                        scene="stable",
                        outcome="normal",
                        reason=skips.get(i, ""),
                        shadow="glint_filtered" if candidates else "observed",
                        fast=dict(candidates=len(candidates), review_candidates=candidates),
                        glints=[dict(bbox=box, boundary_panel="glass-1")] if candidates else [],
                    )
                )
                if name != "warmup":
                    alerts.append(dict(i=i, alerts=[]))
        meta = dict(
            source=frozen["source"],
            ranges=w["ranges"],
            failures=0,
            stats=dict(captured=len(diag)),
            frames=len(diag),
        )
        (folder / "negfast.json").write_text(json.dumps(meta), encoding="utf-8")
        for name, rows in [("diagnostics", diag), ("new", alerts)]:
            (folder / f"negfast-{name}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )
    return root


def test_optional_glass_gate_checks_complete_windows(controls, material_trace, tmp_path):
    original._save(tmp_path, material_trace)
    out = tmp_path / "result.json"
    assert gate.main([str(tmp_path), "--negative", str(controls), "--output", str(out)]) == 0
    result = json.loads(out.read_bytes())
    assert result["passed"] and result["negative"]["passed"]
    assert result["negative"]["control_frames"] == [10464, 10818, 10820]
    assert result["negative"]["scored_frames"] == 302
    assert result["negative"]["fast_observed_frames"] == 169
    assert result["negative"]["fast_alerts"] == 0


@pytest.mark.parametrize(
    "frame,kind", [(10464, "projectile"), (10465, "fast_motion"), (10492, "projectile")]
)
def test_glass_regression_also_detects_delayed_alerts(
    controls, material_trace, tmp_path, frame, kind
):
    original._save(tmp_path, material_trace)
    path = controls / "10462/negfast-new.jsonl"
    rows = [json.loads(s) for s in path.read_bytes().splitlines()]
    next(r for r in rows if r["i"] == frame)["alerts"] = [dict(type=kind)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert gate.check_glass_controls(controls)["alert_frames"] == [frame]
    assert gate.main([str(tmp_path), "--negative", str(controls)]) == 1


@pytest.mark.parametrize(
    "fault",
    ["video", "missing", "type", "mislabel", "skip", "no_candidate", "wrong_box", "no_review"],
)
def test_invalid_glass_evidence_cannot_pass(controls, fault):
    root = controls / "10818"
    if fault == "video":
        path = root / "negfast.json"
        meta = json.loads(path.read_bytes())
        meta["source"] = "unrelated video"
        path.write_text(json.dumps(meta), encoding="utf-8")
    else:
        name = "new" if fault in ("missing", "type", "mislabel") else "diagnostics"
        path = root / f"negfast-{name}.jsonl"
        rows = [json.loads(s) for s in path.read_bytes().splitlines()]
        row = next(r for r in rows if r["i"] == 10820)
        if fault == "missing":
            rows.pop()
        elif fault == "type":
            row["alerts"] = [dict(type="unexpected")]
        elif fault == "mislabel":
            row["alerts"] = [dict(type="anomaly", objects=[dict(class_name="fast_projectile")])]
        elif fault == "skip":
            row["reason"] = "global_motion"
        elif fault == "no_candidate":
            row["fast"]["review_candidates"] = []
        elif fault == "wrong_box":
            row["fast"]["review_candidates"][0]["bbox"] = [0, 0, 1, 1]
        else:
            row["glints"] = []
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError):
        gate.check_glass_controls(controls)
