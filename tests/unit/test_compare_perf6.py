"""End-to-end comparisons with synthetic PERF5S and PERF6 traces."""

import csv
import hashlib
import json

import pytest
from test_audit_perf6 import _case, _partitioned_case, _write

from scripts import check_fast_pass_regression, compare_perf6, export_perf6


def _event(row, kind, group):
    return dict(alert_id=f"evt-{row['i']}", event_group_id=group, detection_type=kind,
                frame_number=row["i"], detected_objects=[{"bbox": [10, 20, 30, 40]}])


@pytest.fixture
def trials(tmp_path, monkeypatch):
    fixture = tmp_path / "fixture.json"
    passes = []
    for j in range(34):
        start, stop = 2 + 10 * j, min(338, 12 + 10 * j)
        boxes = {str(i): [10, 20, 30, 40] for i in range(start, stop)}
        passes.append(dict(id=str(j), start=start, end=stop - 1, boxes_by_frame=boxes))
    _write(tmp_path, {
        "fixture.json": dict(source="a" * 64, frames=360, fps=30, passes=passes),
        "all_pass_baseline.json": dict(source="a" * 64,
                                       first_match={p["id"]: p["start"] for p in passes}),
    })
    monkeypatch.setattr(check_fast_pass_regression, "FIXTURE", fixture)
    sources = {"pressure": "a" * 64, "A": "d" * 64, "B": "c" * 64}
    cases = {}
    for j, tag in enumerate(("C1", "S1", "S2")):
        for clip, digest in sources.items():
            path = compare_perf6._directory(tmp_path, tag, clip)
            path.mkdir()
            camera = clip != "pressure"
            trial = _case(pressure=not camera)
            cases[tag, clip] = trial
            meta = trial["result.json"]
            meta.update(video_sha256=digest, args=dict(tag=path.name, case=clip if camera else "B"))
            plan = trial["stress-plan.json"]
            plan.update(start_ns=j + 10, pid=j + 99)
            if j == 0:
                del meta["isolation"], meta["ai_pid"]
            fast = trial["timings.jsonl"]
            ai = trial["slow.jsonl" if camera else "gpu.jsonl"]
            # Distinct measured clocks, identical source timestamps.
            fast[0]["end"] += j * 0.0001
            ai[0]["end"] -= j * 0.0001
            if camera:
                for row in ai[:2]:
                    row["alerts"] = [_event(row, "persistent_change", "window")]
                meta["slow_alerts"] = 2
            elif j:
                for p in passes:
                    row = fast[p["start"]]
                    row["alerts"] = [_event(row, "projectile", p["id"])]
                meta["fast_alerts"] = len(passes)
            _write(path, trial)

    def update(tag, clip):
        _write(compare_perf6._directory(tmp_path, tag, clip), cases[tag, clip])

    return cases, update


def test_matrix_uses_control_only_as_reference(tmp_path, trials, capsys):
    cases, update = trials
    # All 34 control segments are missed; the control also selects fewer GPU
    # frames. Neither is an acceptance condition on the candidate trials.
    row = cases["C1", "A"]
    row["slow.jsonl"][-1].update(calls=[], views=0)
    row["result.json"]["cuda_views"] -= 28
    update("C1", "A")
    assert compare_perf6.main([str(tmp_path), "C1", "S1", "S2"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["passed"]
    assert len(result["runs"]) == 9 and len(result["comparisons"]) == 6
    old, first, second = result["runs"][:3]
    assert old["matched"] == 0 and first["matched"] == second["on_time"] == 34
    assert first["drops"] == second["drops"] == 0
    assert not result["comparisons"][0]["cuda"]["identical"]
    # At exactly 60 Hz the two excluded calibration frames leave fewer than
    # 60 actual detector calls per second, even without drops.
    assert len(result["failures"]) == 2
    assert all("60 fast calls" in f and "C1" not in f for f in result["failures"])


def test_missing_evidence_for_declared_partition(tmp_path, trials):
    _write(tmp_path, {"S1-p.inputs.json": {
        "tags": ["postnextS1_0"], "profile": "partitioned", "cores": 6,
    }})
    with pytest.raises(ValueError, match="benchmark manifest"):
        compare_perf6.compare(tmp_path, "C1", "S1", "S2")


def test_mixed_candidate_scheduling_is_not_a_repeat(tmp_path, trials):
    cases, update = trials
    trial = cases["S2", "B"]
    trial["focus.json"] = _partitioned_case()["focus.json"]
    trial["focus.json"]["load_pid"] = trial["stress-plan.json"]["pid"]
    update("S2", "B")
    with pytest.raises(ValueError, match="inconsistent candidate scheduling"):
        compare_perf6.compare(tmp_path, "C1", "S1", "S2")


def test_reports_all_failures_even_if_totals_unchanged(tmp_path, trials):
    cases, update = trials
    trial = cases["S2", "A"]
    first, _, last = trial["slow.jsonl"]
    first["alerts"][0]["event_group_id"] = "second-window"
    last.update(calls=[], views=0)
    trial["result.json"]["cuda_views"] -= 28
    update("S2", "A")
    pressure = cases["S1", "pressure"]
    pressure["timings.jsonl"][2]["alerts"] = []
    pressure["result.json"]["fast_alerts"] -= 1
    update("S1", "pressure")
    result = compare_perf6.compare(tmp_path, "C1", "S1", "S2")
    errors = result["failures"]
    assert any("S2_A" in e and "slow_groups increased" in e for e in errors)
    assert any("S2_A" in e and "cuda frame selection changed" in e for e in errors)
    assert any("S1_0" in e and "missed fast passes" in e for e in errors)
    assert not any("notifications increased" in e or "_B_" in e for e in errors)
    assert result["runs"][1]["missed"] == ["0"]


def test_added_fast_alert_not_offset_by_fewer_slow_alerts(tmp_path, trials):
    cases, update = trials
    office = cases["S2", "B"]
    fast = office["timings.jsonl"][32]
    fast["alerts"] = [_event(fast, "projectile", "fast")]
    office["slow.jsonl"][0]["alerts"] = []
    office["result.json"].update(fast_alerts=1, slow_alerts=1)
    update("S2", "B")
    errors = compare_perf6.compare(tmp_path, "C1", "S1", "S2")["failures"]
    assert any("S2_B" in e and "fast_notifications increased" in e for e in errors)


@pytest.mark.parametrize("file,field,value", [
    ("result.json", "video_sha256", "e" * 64),
    ("result.json", "model_sha256", "e" * 64),
    ("result.json", "gpu", "another GPU"),
    ("stress-plan.json", "workload", "different"),
    ("stress-plan.json", "elements", 500),
    ("stress-plan.json", "mask", "0xfff000"),
])
def test_rejects_mixed_inputs(tmp_path, trials, file, field, value):
    cases, update = trials
    cases["S1", "A"][file][field] = value
    update("S1", "A")
    with pytest.raises(ValueError, match="changed|mismatch"):
        compare_perf6.compare(tmp_path, "C1", "S1", "S2")


@pytest.mark.parametrize("clip", ["pressure", "A", "B"])
def test_copied_clocks_are_not_independent_trials(tmp_path, trials, clip):
    cases, update = trials
    cases["S2", clip]["timings.jsonl"] = cases["S1", clip]["timings.jsonl"]
    update("S2", clip)
    with pytest.raises(ValueError, match="repeated replay clocks"):
        compare_perf6.compare(tmp_path, "C1", "S1", "S2")


@pytest.mark.parametrize("args", [["C1", "S1"], ["C1", "S1", "S1"], ["C1", "..", "S2"]])
def test_invalid_trial_arguments_are_structural_errors(tmp_path, args):
    with pytest.raises(SystemExit) as err:
        compare_perf6.main([str(tmp_path), *args])
    assert err.value.code == 2


def test_sustained_load_profile_and_invalid_isolation(tmp_path, trials):
    cases, update = trials
    for key, data in cases.items():
        data["stress-plan.json"].update(workload="sustained", elements=10000)
        update(*key)
    result = compare_perf6.compare(tmp_path, "C1", "S1", "S2")
    assert result["load"]["workload"] == "sustained"
    assert result["load"]["elements"] == 10000
    cases["S1", "A"]["slow.jsonl"][-1]["pid"] = 11
    update("S1", "A")
    with pytest.raises(SystemExit) as err:
        compare_perf6.main([str(tmp_path), "C1", "S1", "S2"])
    assert err.value.code == 2


def _csv_rows(path):
    with path.open(encoding="utf8", newline="") as source:
        return list(csv.DictReader(source))


@pytest.fixture
def export_trials(trials):
    cases, update = trials
    # The basic fixture reuses the same simulated clock for A and B.
    for tag in ("C1", "S1", "S2"):
        cases[tag, "B"]["timings.jsonl"][0]["end"] += 0.0004
        cases[tag, "B"]["slow.jsonl"][0]["end"] -= 0.0004
        update(tag, "B")
    return cases, update


def test_export_retains_failed_runs_and_raw_evidence(tmp_path, export_trials):
    cases, update = export_trials
    fast = cases["S2", "pressure"]["timings.jsonl"]
    fast[2]["alerts"] = []
    fast[3]["alerts"] = [_event(fast[3], "projectile", "0")]
    update("S2", "pressure")

    dest = tmp_path / "reports"
    assert export_perf6.export(tmp_path, dest, [["C1", "S1", "S2"]]) is False
    pressure = _csv_rows(dest / "pressure6.csv")
    assert {(r["tag"], int(r["matched"]), int(r["on_time"])) for r in pressure} == {
        ("C1", 0, 0), ("S1", 34, 34), ("S2", 34, 33),
    }
    assert all(int(r["drops"]) == 0 and float(r["source_fps"]) >= 60
               and float(r["input_late_p95_ms"]) == 0 for r in pressure)
    normal = _csv_rows(dest / "normal6.csv")
    assert len(normal) == 6
    assert {(r["tag"], r["clip"]) for r in normal} == set(cases) - {
        (t, "pressure") for t in ("C1", "S1", "S2")
    }
    assert all(r["alert_frames"] == "2|121" and r["alert_groups"] == "1|1"
               and r["alert_types"] == "persistent_change|persistent_change" for r in normal)

    rows = _csv_rows(dest / "passes6.csv")
    passes = {(r["tag"], r["event"]): r for r in rows}
    assert len(passes) == len(rows) == 3 * 34
    assert sum(int(r["annotated"]) for r in rows) == 3 * 336
    assert all(int(r["dropped"]) == 0 for r in rows)
    assert all(r["dropped_before_15"] == r["dropped_after_15"] == "0" for r in rows)
    lost, hit, late = (passes[t, "0"] for t in ("C1", "S1", "S2"))
    assert lost["status"] == "lost" and lost["first_match"] == lost["delay_ms"] == ""
    assert hit["status"] == "retained" and hit["first_match"] == hit["deadline"] == "2"
    assert late["status"] == "late" and late["first_match"] == "3" and late["deadline"] == "2"
    assert float(late["delay_ms"]) == pytest.approx(21.667, abs=0.001)

    runs = json.loads((dest / "evidence-6.json").read_bytes())["runs"]
    assert len(runs) == len(cases)
    for key in cases:
        path = compare_perf6._directory(tmp_path, *key)
        for name in ("result.json", "timings.jsonl"):
            assert runs[path.name][name] == hashlib.sha256((path / name).read_bytes()).hexdigest()


def test_annotation_context_excludes_the_annotated_interval(tmp_path, export_trials):
    cases, _ = export_trials
    raw = cases["C1", "pressure"]
    folder = compare_perf6._directory(tmp_path, "C1", "pressure")
    _write(folder, {"result.json": {"dropped": [4, 5, 19, 20, 22, 23, 37, 38]}})
    item = dict(id="a", baseline=20, first_match=None, status="lost", delay_ms=None)
    rows = export_perf6._fast(
        folder, dict(tag="C1", missed=["a"], late=[], truth_frames=1),
        dict(prediction_coverage_pct=99, primary=dict(passes=[item])),
        [dict(id="a", boxes_by_frame={"20": [], "21": [], "22": []})],
    )
    assert len(raw["published.json"]) > 38
    assert rows[0]["dropped"] == rows[0]["dropped_before_15"] == rows[0]["dropped_after_15"] == 2


def test_export_invalid_last_run_leaves_no_partial_report(tmp_path, export_trials):
    cases, update = export_trials
    cases["S2", "B"]["slow.jsonl"][-1]["pid"] = 11
    update("S2", "B")
    dest = tmp_path / "reports"
    with pytest.raises(ValueError):
        export_perf6.export(tmp_path, dest, [["C1", "S1", "S2"]])
    assert not dest.exists()


def test_export_rejects_duplicate_timing_files_between_clips(tmp_path, trials):
    dest = tmp_path / "reports"
    with pytest.raises(ValueError, match="repeated timing"):
        export_perf6.export(tmp_path, dest, [["C1", "S1", "S2"]])
    assert not dest.exists()


def test_export_rejects_reused_trial_labels_across_groups(tmp_path, export_trials):
    dest = tmp_path / "reports"
    with pytest.raises(ValueError):
        export_perf6.export(tmp_path, dest, [["C1", "S1", "S2"], ["C1", "S2", "S1"]])
    assert not dest.exists()


def test_export_refuses_to_overwrite_existing_directory(tmp_path, export_trials):
    dest = tmp_path / "reports"
    dest.mkdir()
    existing = dest / "normal6.csv"
    existing.write_bytes(b"earlier report")
    with pytest.raises(FileExistsError):
        export_perf6.export(tmp_path, dest, [["C1", "S1", "S2"]])
    assert list(dest.iterdir()) == [existing] and existing.read_bytes() == b"earlier report"
