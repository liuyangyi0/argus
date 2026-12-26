"""Exercise the isolated AI worker without loading an SDK, a model or a recording."""

import json
import os
import sys
from contextlib import nullcontext
from itertools import count
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from scripts import perf6_ai as ai

START = ("start", 100.0, 200.0, 300.0)
ORDER = ["whole"] + ["small"] * 15 + ["medium"] * 9 + ["large"] * 3


class Pipe:
    def __init__(self, *messages):
        self.pending = list(messages)
        self.sent = []
        self.closed = False

    def recv(self):
        return self.pending.pop(0)

    def send(self, message):
        self.sent.append(message)

    def poll(self):
        return bool(self.pending)

    def close(self):
        self.closed = True


@pytest.mark.parametrize("tag, case", [
    ("postnext9_0", "B"), ("next9_A_1_0", "A"), ("next9_B_1_120", "B"),
])
def test_arguments_keep_source_and_sampling(tag, case):
    args = ai.arguments(tag)
    assert args["kind"] == "heldout-normal" + ("" if case == "A" else "-retry01")
    assert args["stride"] == 1 and args["limit"] == int(tag.split("_")[-1])


@pytest.mark.parametrize("tag", ["../bad_A_1_0", "next9_C_1_0", "next9_B_2_0", "postnext9_-1"])
def test_invalid_trial_rejected_before_start(tag):
    with pytest.raises(RuntimeError):
        ai.arguments(tag)


@pytest.mark.parametrize("fault, message", [
    ("directory", "isolated trial directory"),
    ("source", "isolated source"),
    ("cuda", "CUDA missing"),
    ("hash", "source hash mismatch"),
])
def test_startup_errors_reported_without_initializing_models(tmp_path, monkeypatch, fault, message):
    monkeypatch.chdir(tmp_path)
    tag = "postnext9_0"
    if fault != "directory":
        (tmp_path / tag).mkdir()
    root = tmp_path.parent if fault == "source" else tmp_path
    create = Mock(side_effect=AssertionError("model initialization reached"))
    modules = {
        "argus": NS(__file__=root / "src" / "argus" / "__init__.py"),
        "argus.core.pipeline": NS(PipelineMode=None),
        "argus.preprocessing.scene_profile": NS(runtime_artifact_sha256=None),
        "argus.validation.pipeline_video_eval": NS(create_pipeline=create),
        "torch": NS(cuda=NS(is_available=lambda: fault != "cuda")),
        "cv2": NS(),
        "yaml": NS(),
        "lab_common": NS(cam=None, digest=lambda path: "wrong", load=None, model=None,
                         registry=None, scene=None, source=lambda kind: ("B", "verified"),
                         period_setup=None),
        "fit_scales": NS(check=lambda: None, counts={}, tensor_hash=None),
        "perf5_graph": NS(),
    }
    for key, value in modules.items():
        monkeypatch.setitem(sys.modules, key, value)
    control = Pipe()
    with pytest.raises(RuntimeError, match=message):
        ai.run(tag, control, None, None)
    assert control.closed and len(control.sent) == 1
    assert control.sent[0][0] == "error" and message in control.sent[0][1]
    create.assert_not_called()


@pytest.fixture
def replay(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ticks = count(101)
    monkeypatch.setattr(ai, "now", lambda: float(next(ticks)))
    monkeypatch.setattr(ai, "time", NS(process_time=lambda: next(ticks) / 100))
    monkeypatch.setattr(ai, "gc", NS(collect=lambda: None))
    state = NS(control=Pipe(START), order=ORDER.copy(), sync=Mock(), frames=[], stop=("stop",))
    trace = []
    state.slot = NS(read=Mock(return_value=NS(shape=(1080, 1920, 3), dtype=NS(name="uint8"))))
    image = NS(to_ndarray=Mock(return_value=state.slot.read.return_value))
    stream = NS(codec_context=NS(name="mjpeg"))
    video = NS(streams=NS(video=[stream]), decode=lambda s: iter([image] * 3))
    monkeypatch.setitem(sys.modules, "av", NS(open=lambda path: nullcontext(video)))
    monkeypatch.setitem(sys.modules, "torch", NS(cuda=NS(synchronize=state.sync)))
    monkeypatch.setitem(sys.modules, "argus.capture.camera", NS(FrameData=NS))
    monkeypatch.setitem(sys.modules, "argus.core.frame_identity", NS(
        FrameIdentity=lambda *args, **kw: NS(times=args[5:], **kw),
    ))
    monkeypatch.setitem(sys.modules, "argus.validation.pipeline_video_eval", NS(
        _serialize_alert=lambda alert, ts: alert,
    ))

    def predict(frame):
        trace.extend(state.order)
        if state.stop is not None:
            state.control.pending.append(state.stop)
        return NS(detection_failed=False, anomaly_score=0.25)

    def process(frame):
        state.frames.append(frame)
        if frame.frame_number == 2:  # Scene calibration does not use the model.
            return None
        detector.predict(frame.frame)
        return {"detection_type": state.kind}

    state.kind = "persistent_change"
    detector = NS(predict=predict)
    pipe = NS(process_frame=process, _last_emitted_alerts=[], _last_detection_failed=False,
              stats=NS(frames_timeout=0), _last_frame_outcome_kind="pass",
              get_scene_guard_status=lambda: {"usable": len(state.frames) > 1},
              get_diagnostics_buffer=lambda: NS(get_recent=lambda n: state.frames[-1:]))

    def prepare(args, out, stack):
        return {"ai_pid": os.getpid()}, "B", "camera", pipe, detector, trace, ORDER

    monkeypatch.setattr(ai, "_prepare", prepare)

    def run(*frames):
        pressure = not frames
        tag = "postnext9_0" if pressure else "next9_A_1_0"
        out = tmp_path / tag
        out.mkdir()
        if not pressure:
            state.stop = None
        state.data = None if pressure else Pipe(*frames, None)
        ai.run(tag, state.control, state.data, None if pressure else state.slot)
        assert state.control.closed and (pressure or state.data.closed)
        assert state.control.sent[0] == ("ready", {"ai_pid": os.getpid()})
        assert state.control.sent[1][0] == "done"
        log = out / ("gpu.jsonl" if pressure else "slow.jsonl")
        rows = [json.loads(line) for line in log.read_bytes().splitlines()]
        done = state.control.sent[1][1]
        assert done["cpu_s"] > 0
        assert done["first_start"] == rows[0]["start"] and done["last_end"] == rows[-1]["end"]
        assert all(row["pid"] == os.getpid() for row in rows)
        return rows, done

    state.run = run
    return state


def test_pressure_waits_for_prediction_and_explicit_stop(replay):
    rows, done = replay.run()
    assert len(rows) == done["cuda_calls"] == 1
    assert rows[0]["views"] == done["cuda_views"] == 28
    assert rows[0]["i"] == 0 and rows[0]["score"] == 0.25
    assert replay.sync.call_count == 2  # Ready, then completed prediction.
    replay.slot.read.assert_not_called()


def test_office_acknowledges_exact_logged_row_and_source_clock(replay):
    rows, done = replay.run((2, 0.03), (120, 2.0))
    assert rows == replay.data.sent
    assert [r["views"] for r in rows] == [0, 28]
    assert [r["pts"] for r in rows] == [0.03, 2.0]
    assert [call.args for call in replay.slot.read.call_args_list] == [(2,), (120,)]
    frame = replay.frames[-1]
    assert frame.identity.times == (302.0, 202.0)
    assert frame.identity.source_frame_index == frame.frame_number == 120
    assert done["cuda_calls"] == done["slow_alerts"] == 1 and done["slow_frames"] == 2


@pytest.mark.parametrize("fault, message", [
    ("clock", "invalid parent clock"), ("stop", "invalid pressure termination"),
    ("eof", "load ended"), ("route", "pressure prediction failed"),
])
def test_invalid_pressure_never_reports_done(replay, fault, message):
    if fault == "clock":
        replay.control.pending[0] = ("start", float("nan"), 2, 3)
    elif fault == "stop":
        replay.stop = ("pause",)
    elif fault == "eof":
        replay.stop = None
    else:
        replay.order.reverse()
    with pytest.raises(RuntimeError, match=message):
        replay.run()
    assert replay.control.closed and [x[0] for x in replay.control.sent] == ["ready", "error"]


@pytest.mark.parametrize("fault, message", [
    ("source", "unordered office"), ("payload", "bad slow frame"),
    ("route", "28-view"), ("lane", "projectile emitted"),
])
def test_office_rejects_invalid_output_before_ack(replay, fault, message):
    if fault == "payload":
        replay.slot.read.return_value.shape = (720, 1280, 3)
    elif fault == "route":
        replay.order.pop()
    else:
        replay.kind = "projectile"
    with pytest.raises(RuntimeError, match=message):
        replay.run((2 if fault == "source" else 120, 0.03), (2, 2.0))
    assert replay.control.closed and replay.data.closed and replay.control.sent[-1][0] == "error"
    assert len(replay.data.sent) == int(fault == "source")
