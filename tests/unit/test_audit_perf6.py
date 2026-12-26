"""Offline checks for mixed-process replay evidence, without launching workers."""

import json

import pytest

from scripts import audit_perf6, check_fast_pass_regression


def _case(pressure=False):
    n, hz = (360, 60) if pressure else (242, 60.5)
    pub, fast = [], []
    for i in range(n):
        t = i / hz
        stages = dict(guard=0.8)
        if i < 3 or i % 60 == 0:
            stages.update(scene_index=i, scene_owner_tid=41, scene_tid=42, scene_wait_ms=0.4,
                          scene_compute_ms=0.6, scene_prefetched=i < 3, orb_cuda_ms=0.2)
        else:
            stages["sentinel_cached"] = 0.05
        if i >= 2:
            stages.update(motion=0.3, recover=0.2)
        fast.append(dict(i=i, pts=t, start=t + 0.003, end=t + 0.005, stages=stages,
                         scene="stable" if i >= 2 else "calibrating", alerts=[], q=1,
                         fast_called=i >= 2))
        if pressure:
            pub.append([i, t, t, t + 0.001])
            fast[-1].update(media_pts=i / 30, prep_start=t + 0.001, prep_end=t + 0.002,
                            shift=[0, 0])
        else:
            pub.append([i, t, t])
            fast[-1].update(pass_slow=i >= 2, slow_enqueued=i in (2, 121))
    iso = dict(mode="pressure" if pressure else "office", fast_pid=11, ai_pid=22,
               transfers=0 if pressure else 3, load_cores=6, scene_worker=True, cpu_s=1.2)
    meta = dict(video_sha256="a" * 64, model_sha256="b" * 64, gpu="test",
                complete=True, eof=True, sampled=False, input_frames=n, isolation=iso, ai_pid=22,
                backend={"expected": "torch-cuda", "actual": "torch-cuda"},
                capacity=48, peak_q=1, fast_frames=n, dropped=[], fast_called=n - 2,
                fast_elapsed=fast[-1]["end"], fast_alerts=0)
    data = {
        "result.json": meta, "timings.jsonl": fast, "published.json": pub,
        "resource.jsonl": [dict(t=i, interval=1, busy=80, proc=15) for i in range(1, 7)],
        "stress-plan.json": dict(cores=6, threads=12, pid=33, parent=11, mask="0xfff",
                                 duty=1, period_ns=10**9, busy_ns=10**9,
                                 start_ns=123, clock="perf_counter_ns"),
        "stress.jsonl": [dict(sec=i, cpu=9 * i) for i in range(1, int(n / hz) + 1)],
    }
    if pressure:
        data["gpu.jsonl"] = [
            dict(i=i, start=i + 0.02, end=i + 1, views=28, score=0.2, pid=22)
            for i in range(6)
        ]
        meta.update(office_sha256="c" * 64, cuda_calls=6, cuda_views=6 * 28)
    else:
        data["slow.jsonl"] = [
            dict(i=i, pts=i / hz, start=i / hz + 0.01, end=i / hz + 0.16,
                 alerts=[], pid=22, views=28, calls=[[130, False, 0.4]])
            for i in (2, 121, 241)
        ]
        stats = dict(period_s=2.0, skip_initial=False, capacity=2, closed=True,
                     offered=240, selected=2, skipped=238, overflow=0, missing_ticks=0,
                     drained_last=1, taken=3, pending=0, peak_pending=1)
        meta.update(schedule=stats, elapsed=4.2, slow_alerts=0, slow_offered=240,
                    slow_frames=3, slow_replaced=0, cuda_views=3 * 28)
    return data


def _write(folder, data):
    for name, obj in data.items():
        text = (json.dumps(obj) if name.endswith(".json")
                else "".join(json.dumps(row) + "\n" for row in obj))
        (folder / name).write_text(text, encoding="utf8")
    return folder


def _partitioned_case():
    data = _case()
    restored = dict(active_verified=True, complete=True, restored=True)
    masks = dict(load_mask="0xfff", fast_mask="0x3f000", ai_mask="0xc0000", camera_mask="0xff000")
    data["focus.json"] = dict(fast_pid=11, load_pid=33, priority_class=0x8000, load_mask="0xfff",
                              fast_mask="0xff000", active_verified=True, complete=True,
                              normal_restored=True, gc_restored=True)
    data["partition.json"] = dict(**restored, **masks, fast_pid=11, load_pid=33,
                                  ai_pid=22, ai_restored=True)
    data["ai-partition.json"] = dict(**restored, **masks, ai_pid=22, priority_class=0x20)
    return data


def test_audit_scheduling_at_context_exit(tmp_path):
    trial = _partitioned_case()
    assert audit_perf6.audit(_write(tmp_path, trial))["scheduling"] == "partitioned"
    for name in ("partition.json", "ai-partition.json"):
        (tmp_path / name).unlink()
    assert audit_perf6.audit(tmp_path)["scheduling"] == "focused"
    (tmp_path / "focus.json").unlink()
    assert audit_perf6.audit(tmp_path)["scheduling"] == "shared"


@pytest.mark.parametrize("file", ["focus", "partition", "ai-partition"])
def test_rejects_partial_partition_evidence(tmp_path, file):
    trial = _partitioned_case()
    del trial[file + ".json"]
    with pytest.raises(ValueError):
        audit_perf6.audit(_write(tmp_path, trial))


@pytest.mark.parametrize("file,field,value", [
    ("focus", "priority_class", 32), ("focus", "normal_restored", 1),
    ("focus", "gc_restored", False), ("focus", "fast_mask", "0xffff"),
    ("partition", "fast_pid", 33), ("partition", "load_pid", 22),
    ("partition", "ai_restored", False), ("partition", "fast_mask", "0xff000"),
    ("ai-partition", "ai_mask", "0xff000"), ("ai-partition", "ai_pid", 11),
    ("ai-partition", "priority_class", 32768), ("ai-partition", "restored", False),
])
def test_rejects_invalid_partition_evidence(tmp_path, file, field, value):
    trial = _partitioned_case()
    trial[file + ".json"][field] = value
    with pytest.raises(ValueError):
        audit_perf6.audit(_write(tmp_path, trial))


def test_full_office_isolation_and_cuda_selection(tmp_path, capsys):
    data = _case()
    path = _write(tmp_path, data)
    assert audit_perf6.main([str(path), "--strict"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["failures"] == []
    result, = output["runs"]
    assert result["scene"]["count"] == 7
    assert result["scene"]["prefetched"] == 3
    assert result["scene"]["compute_ms"]["p95"] == pytest.approx(0.6)
    assert result["scene"]["wait_ms"]["p95"] == pytest.approx(0.4)
    assert result["stress"]["mean_logical_cpus"] == pytest.approx(9)
    assert result["cuda_indices"] == [2, 121, 241]


def test_pressure_gate_uses_full_inventory_and_retains_failures(monkeypatch, tmp_path, capsys):
    data = _case(pressure=True)
    # A synthetic full 34-pass fixture exercises the same frame and IoU gate.
    passes = []
    for j in range(34):
        start, stop = 2 + 10 * j, min(338, 12 + 10 * j)
        boxes = {str(i): [10, 20, 30, 40] for i in range(start, stop)}
        passes.append(dict(id=str(j), start=start, end=stop - 1, boxes_by_frame=boxes))
    source = data["result.json"]["video_sha256"]
    data["fixture.json"] = dict(source=source, frames=360, fps=30, passes=passes)
    data["all_pass_baseline.json"] = dict(
        source=source, first_match={p["id"]: p["start"] for p in passes},
    )
    monkeypatch.setattr(check_fast_pass_regression, "FIXTURE", tmp_path / "fixture.json")
    path = _write(tmp_path, data)
    assert audit_perf6.main([str(path)]) == 0
    before = json.loads(capsys.readouterr().out)
    assert before["runs"][0]["primary"]["matched"] == 0
    assert before["runs"][0]["primary"]["total"] == 34
    assert before["runs"][0]["guard_skipped"] == 2
    assert audit_perf6.main(["--strict", str(path)]) == 1
    assert json.loads(capsys.readouterr().out) == before


@pytest.mark.parametrize("field,value", [
    ("mode", "pressure"), ("ai_pid", 11), ("fast_pid", True), ("ai_pid", 0),
    ("transfers", 2), ("cpu_s", 0), ("cpu_s", float("nan")),
    ("scene_worker", 1), ("load_cores", False), ("load_cores", 4),
])
def test_rejects_invalid_process_or_transfer_evidence(tmp_path, field, value):
    data = _case()
    data["result.json"]["isolation"][field] = value
    with pytest.raises(ValueError):
        audit_perf6.audit(_write(tmp_path, data))


@pytest.mark.parametrize("field,value", [
    ("scene_owner_tid", 42), ("scene_tid", False), ("scene_tid", 123),
    ("scene_prefetched", 0), ("scene_compute_ms", None), ("scene_compute_ms", -1),
    ("scene_wait_ms", -1), ("scene_wait_ms", float("nan")), ("scene_wait_ms", 10),
    ("scene_index", 59), ("scene_index", None),
])
def test_wrong_worker_frame_or_duration(tmp_path, field, value):
    data = _case()
    data["timings.jsonl"][60]["stages"][field] = value
    with pytest.raises(ValueError):
        audit_perf6.audit(_write(tmp_path, data))


@pytest.mark.parametrize("field,value", [
    ("pid", 22), ("parent", 33), ("threads", 4), ("mask", "0x1"),
    ("duty", 0.5), ("busy_ns", -1), ("clock", "other"),
])
def test_wrong_stress_plan(tmp_path, field, value):
    data = _case()
    data["stress-plan.json"][field] = value
    with pytest.raises(ValueError):
        audit_perf6.audit(_write(tmp_path, data))


@pytest.mark.parametrize("samples", [
    [], [(1, 4)], [(1, 0), (3, 0)], [(1, 2), (3, 2)], [(1, 2), (3, 1)], [(1, 2), (1, 3)],
    [(1, 2), (3, 50)], [(1, 2), (2, float("nan"))],
])
def test_missing_load_or_invalid_cpu_trace(tmp_path, samples):
    data = _case()
    data["stress.jsonl"] = [dict(sec=s, cpu=c) for s, c in samples]
    with pytest.raises(ValueError):
        audit_perf6.audit(_write(tmp_path, data))


def test_calibration_cannot_move_or_replace_a_call(tmp_path):
    data = _case()
    data["timings.jsonl"][0]["scene"] = "stable"
    with pytest.raises(ValueError, match="calibration"):
        audit_perf6.audit(_write(tmp_path, data))
    data["timings.jsonl"][0]["scene"] = "calibrating"
    row = data["timings.jsonl"][100]
    row["fast_called"] = False
    del row["stages"]["motion"]
    data["result.json"]["fast_called"] -= 1
    with pytest.raises(ValueError, match="calibration"):
        audit_perf6.audit(_write(tmp_path, data))


def test_rejects_wrong_ai_pid_or_ambiguous_trace(tmp_path):
    data = _case()
    data["slow.jsonl"][-1]["pid"] = 11
    path = _write(tmp_path, data)
    with pytest.raises(ValueError, match="AI trace"):
        audit_perf6.audit(path)
    (tmp_path / "gpu.jsonl").touch()
    with pytest.raises(SystemExit) as exc:
        audit_perf6.main([str(path)])
    assert exc.value.code == 2


def test_strict_does_not_round_up_actual_fps_or_ignore_slow_gaps():
    report = dict(run="office", fast_fps=60.0, fast_called=60, fast_elapsed_s=1.0000001, dropped=0,
                  schedule=dict(overflow=1, missing_ticks=0))
    errors = list(audit_perf6._failures(report))
    assert len(errors) == 2
    assert "60" in errors[0] and "slow" in errors[1]
