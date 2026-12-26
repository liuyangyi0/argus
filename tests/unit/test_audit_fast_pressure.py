"""Conservation, clock ordering and evidence checks for continuous 60 Hz replays."""

import json

import pytest

from scripts.audit_fast_pressure import audit, main


@pytest.fixture
def sample(tmp_path):
    data = {
        "result.json": {
            "input_frames": 4, "complete": True, "eof": True, "sampled": False,
            "video_sha256": "1" * 64, "model_sha256": "2" * 64, "office_sha256": "3" * 64,
            "backend": {"actual": "torch-cuda", "expected": "torch-cuda"},
            "dropped": [2], "fast_frames": 3, "fast_elapsed": 0.42,
            "peak_q": 1, "fast_called": 2, "fast_alerts": 0, "cuda_calls": 1,
            "cuda_views": 28,
        },
        "published.json": [[i, i / 10, i / 10, i / 10 + 0.01] for i in range(4)],
        "timings.jsonl": [
            dict(i=0, pts=0, prep_start=0.02, prep_end=0.04, start=0.05, end=0.20,
                 fast_called=False, q=1, alerts=[], stages={}),
            dict(i=1, pts=0.1, prep_start=0.12, prep_end=0.17, start=0.21, end=0.31,
                 fast_called=True, q=0, alerts=[], stages={"motion": 0.5, "recover": 1}),
            dict(i=3, pts=0.3, prep_start=0.32, prep_end=0.35, start=0.38, end=0.42,
                 fast_called=True, q=0, alerts=[], stages={"motion": 1, "recover": 2}),
        ],
        "gpu.jsonl": [dict(i=0, start=0.09, end=0.45, views=28, score=0.21)],
        "resource.jsonl": [
            dict(t=0.1, interval=0.1, busy=80, proc=20),
            dict(t=0.5, interval=0.4, busy=38, proc=17),
        ],
    }

    def write():
        for name, rows in data.items():
            text = (json.dumps(rows) if name.endswith(".json")
                    else "".join(json.dumps(r) + "\n" for r in rows))
            (tmp_path / name).write_text(text, encoding="utf-8")
        return audit(tmp_path, fps=10)

    return data, write


def test_time_partition_and_resource_weighting(sample):
    _, write = sample
    out = write()
    assert out["loss_pct"] == 25
    assert out["fast_calls"] == 2
    assert out["guard_skipped"] == 1
    assert out["fast_fps"] == pytest.approx(2 / 0.42, abs=0.0001)
    # Only the second frame waited for the previous frame. Preparation
    # overlapped the first frame's service until t=0.17.
    parts = out["milliseconds"]
    assert parts["ordered_wait"]["max"] == 30
    assert parts["ordered_wait"]["mean"] == 10
    assert parts["handoff"]["max"] == 30
    assert parts["frame_delay"]["p95"] == 210
    assert out["host"]["coverage_pct"] == 100
    assert out["host"]["cpu_pct"] == 48
    assert out["prediction_coverage_pct"] == 78.571
    assert out["max_prediction_gap_ms"] == 90


def test_explicit_zero_loss_gate_preserves_report(sample, tmp_path, capsys):
    data, write = sample
    write()
    args = [str(tmp_path), "--fps", "10"]
    assert main(args) == 0
    before = json.loads(capsys.readouterr().out)
    assert main([*args, "--fail-on-drop"]) == 1
    assert json.loads(capsys.readouterr().out) == before
    data["result.json"].update(dropped=[], fast_frames=4)
    data["timings.jsonl"].insert(2, dict(
        i=2, pts=0.2, prep_start=0.22, prep_end=0.27, start=0.32, end=0.33,
        fast_called=False, q=1, alerts=[], stages={},
    ))
    write()
    assert main([*args, "--fail-on-drop"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["loss_count"] == 0
    # A consumer can drain the queue without running the detector at all.
    for row in data["timings.jsonl"]:
        row.update(fast_called=False, stages={})
    data["result.json"]["fast_called"] = 0
    with pytest.raises(ValueError, match="fast totals"):
        write()
    with pytest.raises(SystemExit) as exc:
        main([*args, "--fail-on-drop"])
    assert exc.value.code == 2


def test_guard_cannot_issue_detection(sample):
    data, write = sample
    data["timings.jsonl"][0]["alerts"] = [{"frame_number": 0, "detection_type": "projectile"}]
    data["result.json"]["fast_alerts"] = 1
    with pytest.raises(ValueError, match="alert attribution"):
        write()


@pytest.mark.parametrize("file,index,field,value", [
    ("result.json", None, "complete", False),
    ("result.json", None, "sampled", True),
    ("result.json", None, "args", {"stride": 3}),
    ("result.json", None, "cuda_calls", True),
    ("result.json", None, "model_sha256", "not-a-hash"),
    ("result.json", None, "peak_q", 49),
    ("result.json", None, "backend", {"actual": "openvino", "expected": "torch-cuda"}),
    ("result.json", None, "dropped", [2, 2]),
    ("result.json", None, "dropped", [3]),
    ("result.json", None, "fast_frames", 4),
    ("result.json", None, "cuda_calls", 2),
    ("timings.jsonl", 0, "prep_start", 0.005),
    ("timings.jsonl", 0, "prep_end", 0.06),
    ("timings.jsonl", 1, "start", 0.19),
    ("timings.jsonl", 1, "stages", {}),
    ("timings.jsonl", 1, "stages", {"recover": 1}),
    ("timings.jsonl", 1, "stages", {"motion": 1, "recover": -1}),
    ("timings.jsonl", 1, "stages", {"motion": float("inf"), "recover": 1}),
    ("timings.jsonl", 0, "stages", {"motion": 2}),
    ("timings.jsonl", 2, "alerts", [{"frame_number": 1, "detection_type": "projectile"}]),
    ("gpu.jsonl", 0, "end", 0.11),
    ("gpu.jsonl", 0, "views", 27),
    ("gpu.jsonl", 0, "score", float("nan")),
    ("resource.jsonl", 1, "t", 1),
    ("resource.jsonl", 1, "busy", float("nan")),
    ("published.json", 3, 2, 0.15),
    ("published.json", 2, 1, 0.29),
])
def test_rejects_damaged_pressure_evidence(sample, file, index, field, value):
    data, write = sample
    target = data[file] if index is None else data[file][index]
    target[field] = value
    with pytest.raises(ValueError):
        write()
