"""The audit must not label an incomplete run as zero-loss."""

import json

import pytest

from scripts.audit_split_replay import audit


@pytest.fixture
def logs(tmp_path):
    pub = [[i, i / 10, i / 10] for i in range(5)]
    meta = {
        "video_sha256": "video", "model_sha256": "model", "gpu": "test",
        "complete": True, "eof": True, "input_frames": 5,
        "backend": {"expected": "torch-cuda", "actual": "torch-cuda"},
        "capacity": 2, "peak_q": 1, "fast_frames": 4, "dropped": [1],
        "fast_called": 3, "fast_elapsed": 0.5, "fast_alerts": 1, "slow_alerts": 0,
        "slow_offered": 3, "slow_frames": 1, "slow_replaced": 2, "cuda_views": 28,
    }
    fast = [
        dict(i=i, pts=pts, start=pts, end=(i + 1) / 10, q=1,
             fast_called=i != 0, pass_slow=i != 0, alerts=[])
        for i, pts, _ in pub if i != 1
    ]
    fast[-1]["alerts"] = [{"frame_number": 4, "detection_type": "projectile"}]
    slow = [
        dict(i=3, pts=0.3, start=0.4, end=0.7, views=28, calls=[[300, False, 0.3]], alerts=[])
    ]

    def write():
        for name, data in (("published", pub), ("result", meta)):
            (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf8")
        for name, data in (("timings", fast), ("slow", slow)):
            (tmp_path / f"{name}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in data), encoding="utf8"
            )
        return tmp_path

    return write, meta, fast, slow


def test_distinguishes_drop_skip_and_coalescing(logs):
    report = audit(logs[0]())
    assert report["fast_fps"] == 6
    assert report["dropped"] == report["guard_skipped"] == 1
    assert report["slow_replaced"] == 2
    assert report["drop_pct"] == 20
    assert report["cuda_calls"] == 1
    assert report["fast_p95_ms"] == 100
    assert report["slow_p95_ms"] == 400


@pytest.mark.parametrize("field,value", [
    ("eof", False), ("complete", False), ("fast_elapsed", 0.02),
    ("backend", {"expected": "torch-cuda", "actual": "openvino"}),
    ("dropped", []), ("dropped", [1, 1]), ("dropped", [7]),
    ("peak_q", 3), ("cuda_views", 0), ("slow_replaced", 0), ("fast_alerts", 0),
])
def test_rejects_summary_drift(logs, field, value):
    write, meta, _, _ = logs
    meta[field] = value
    with pytest.raises(ValueError):
        audit(write())


@pytest.mark.parametrize("change", [
    "duplicate", "stale_alert", "wrong_lane", "overlap", "time_travel",
    "incomplete_inference", "inference_failed", "not_offered",
])
def test_rejects_corrupt_trace(logs, change):
    write, _, fast, slow = logs
    if change == "duplicate":
        fast[1]["i"] = 0
    elif change == "stale_alert":
        fast[-1]["alerts"][0]["frame_number"] = 3
    elif change == "wrong_lane":
        fast[-1]["alerts"][0]["detection_type"] = "persistent"
    elif change == "overlap":
        fast[1]["end"] = 0.4
    elif change == "time_travel":
        slow[0]["start"] = 0.25
    elif change == "incomplete_inference":
        slow[0]["calls"] = []
    elif change == "inference_failed":
        slow[0]["calls"][0][1] = True
    else:
        slow[0]["i"] = 0
    with pytest.raises(ValueError):
        audit(write())
