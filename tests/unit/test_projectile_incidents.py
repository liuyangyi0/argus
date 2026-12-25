"""Check causal grouping using both measured tracks and independent moving objects."""

import copy
import io
import json

import pytest

import test_fast_pass_regression as original
from argus.alerts.projectile_incidents import ProjectileIncidents
from scripts import group_projectile_alerts as replay

trace = original.trace


def _alert(uid, x, *, y=250, step=80, single=False, epoch=0, scale=1, **overrides):
    points = [
        dict(t=epoch + i / 30, x=(x + i * step) * scale, y=y * scale)
        for i in ([0] if single else [-2, -1, 0])
    ]
    obj = dict(class_name="fast_projectile", trajectory_points=points)
    event = dict(
        id=uid, type="projectile", camera_id="cam", zone_id="z", severity="high", objects=[obj]
    )
    event.update(overrides)
    return event


def _send(merger, frame, *events, scale=1, t=None):
    return merger.group(
        list(events),
        frame=frame,
        timestamp=frame / 30 if t is None else t,
        shape=(int(1080 * scale), int(1920 * scale)),
    )


def test_frozen_measured_events_preserve_all_first_reports_and_replay_geometry(tmp_path, trace):
    evidence = json.loads(replay.FIXTURE.with_name("projectile_alert_sequence.json").read_bytes())
    meta, diag, logs, _ = trace
    assert meta["source"] == evidence["source"]
    assert evidence["fps"] == 30 and evidence["processed_size"] == [1920, 1080]
    for event in evidence["events"]:
        i = event["i"]
        diag[i]["alignment"] = event["alignment"]
        obj = dict(
            bbox=event["bbox"],
            class_name="fast_projectile",
            trajectory_points=event["trajectory_points"],
        )
        logs[i]["alerts"] = [_alert(str(i), 0, objects=[obj], boxes=[event["bbox"]])]
    original._save(tmp_path, trace)
    old = (tmp_path / "fast-new.jsonl").read_bytes()
    folder = tmp_path / "incidents"
    result = replay.group_replay(tmp_path, folder)
    assert result["passed"]
    assert result["before"]["projectile"] == 56
    assert result["after"]["projectile"] == 34
    assert result["merged"] == dict(
        single_continuation=4, overlapping_paths=5, path_continuation=13
    )
    assert result["before_gate"]["passes"] == result["after_gate"]["passes"]
    assert old == (tmp_path / "fast-new.jsonl").read_bytes()
    parents = set()
    for row in map(json.loads, (folder / "fast-new.jsonl").read_bytes().splitlines()):
        for link in row["links"]:
            assert link["first_id"] in parents and link["first_frame"] < row["i"]
        parents.update(a["id"] for a in row["alerts"])
    with pytest.raises(ValueError, match="already grouped"):
        replay.group_replay(folder, tmp_path / "second")


@pytest.mark.parametrize("scale", [0.5, 1, 2])
def test_scale_and_epoch_consistency_with_original_evidence_untouched(scale):
    merger = ProjectileIncidents()
    a = _alert("first", 450, scale=scale)
    b = _alert("next", 530, epoch=1700000000, scale=scale)
    c = _alert("last", 610, single=True, epoch=1700000000, scale=scale)
    original_events = copy.deepcopy([a, b, c])
    assert _send(merger, 20, a, scale=scale) == ([a], [])
    for i, event in enumerate((b, c), 21):
        kept, links = _send(merger, i, event, scale=scale)
        assert kept == [] and links[0]["first_id"] == "first"
        assert links[0]["id"] == event["id"] and links[0]["first_frame"] == 20
    assert [a, b, c] == original_events


@pytest.mark.parametrize(
    "next_alert",
    [
        _alert("reverse", 580, step=-80),
        _alert("parallel", 580, y=460),
        _alert("restarted", 400),
        _alert("other", 580, camera_id="other"),
        _alert("zone", 580, zone_id="other"),
        _alert("urgent", 580, severity="critical"),
        _alert("wet", 580, type="water"),
        _alert("stationary", 580, type="persistent_change"),
        _alert("anomaly", 580, type="anomaly"),
        _alert("invalid", 580, step=0),
        _alert("nan", 580, epoch=float("nan")),
        _alert("invalid_xy", 580, y=1080),
        _alert("empty", 580, objects=[]),
        _alert("multiple", 580, objects=_alert("a", 580)["objects"] * 2),
        _alert("other_class", 580, objects=[{"class_name": "water"}]),
    ],
)
def test_unrelated_ambiguous_or_invalid_alerts_pass_through(next_alert):
    merger = ProjectileIncidents()
    _send(merger, 0, _alert("a", 500))
    assert _send(merger, 1, next_alert) == ([next_alert], [])


def test_no_same_frame_collapse_or_ambiguous_previous_match():
    m = ProjectileIncidents()
    a, b = _alert("a", 500), _alert("b", 500, y=260)
    assert _send(m, 0, a, b) == ([a, b], [])
    c = _alert("c", 580)
    assert _send(m, 1, c) == ([c], [])
    m.reset()
    _send(m, 0, a)
    # Both previous paths can lead to the next point within its time and
    # uncertainty bounds, but the second is too far across to merge at t=1.
    b = _alert("b", 580, y=305)
    assert _send(m, 1, b) == ([b], [])
    for i in (2, 3):
        _send(m, i)
    c = _alert("c", 820, y=277, single=True)
    assert _send(m, 4, c) == ([c], [])


def test_first_point_does_not_open_a_track_and_single_cannot_extend_forever():
    m = ProjectileIncidents()
    _send(m, 0, _alert("a", 500, single=True))
    b = _alert("b", 580)
    assert _send(m, 1, b) == ([b], [])
    assert not _send(m, 2, _alert("c", 660, single=True))[0]
    d = _alert("d", 740, single=True)
    assert _send(m, 3, d) == ([d], [])


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(frame=26),  # forward seek exceeding _MAX_AGE (16/30 > 0.5s)
        dict(frame=9),   # backward/non-monotonic frame
        dict(frame=11, t=0),
        dict(frame=11, scale=2),
    ],
)
def test_seek_clock_rewind_and_shape_change_reset_association(kwargs):
    m = ProjectileIncidents()
    _send(m, 10, _alert("a", 200))
    x_next = max(200, 200 + (kwargs["frame"] - 10) * 80)
    b = _alert("b", x_next, scale=kwargs.get("scale", 1))
    assert _send(m, kwargs["frame"], b, scale=kwargs.get("scale", 1), t=kwargs.get("t")) == (
        [b],
        [],
    )


def test_single_dropped_frame_preserves_continuity_unless_strict():
    m = ProjectileIncidents()
    _send(m, 10, _alert("a", 500))
    b = _alert("b", 500 + 2 * 80)
    kept, links = _send(m, 12, b)
    assert kept == []
    assert len(links) == 1
    assert links[0]["first_id"] == "a"
    assert links[0]["first_frame"] == 10

    strict = ProjectileIncidents(strict_consecutive_frames=True)
    _send(strict, 10, _alert("a", 500))
    assert _send(strict, 12, b) == ([b], [])


def test_window_expires_from_first_even_when_continuations_arrive():
    m = ProjectileIncidents()
    for i in range(17):
        event = _alert(str(i), 300 + 80 * i)
        kept, links = _send(m, i, event)
        assert bool(kept) == (i in (0, 16))
        if links:
            assert links[0]["first_frame"] == 0


def test_normal_exposure_includes_blocked_frames_and_all_emitted_channels():
    def stream():
        for i in range(54000):
            diag = dict(outcome="blocked" if i == 0 else "normal", scene="stable", reason="")
            events = (
                {
                    1: [_alert("a", 500)],
                    2: [_alert("b", 580), _alert("wet", 580, type="water")],
                }.get(i, [])
                if i <= 2
                else []
            )
            yield diag, dict(i=i, alerts=events)

    result = replay._group(stream(), io.StringIO(), 30, (1080, 1920), True)
    assert result["video_hours"] == 0.5 and result["outcomes"]["blocked"] == 1
    assert result["unblocked_frames"] == 53999 and not result["complete_coverage"]
    assert result["fp_per_hour"]["before"] == dict(total=6, by_type={"projectile": 4, "water": 2})
    assert result["fp_per_hour"]["after"] == dict(total=4, by_type={"projectile": 2, "water": 2})


def test_invalid_normal_evidence_cannot_produce_a_rate():
    meta = dict(
        source=json.loads(replay.CONTROLS.read_bytes())["source"],
        frames=54000,
        stats=dict(captured=54000),
        ranges=[["continuous", 0, 53999]],
        failures=0,
    )
    first = dict(
        i=0, shadow="observed", outcome="normal", part="continuous", scene="stable", reason=""
    )
    rows = [dict(i=0, alerts=[])]
    with pytest.raises(ValueError, match="truncated"):
        replay._group(
            replay._continuous(meta, [first], rows), io.StringIO(), 30, (1080, 1920), True
        )
    with pytest.raises(ValueError, match="frame 1"):
        list(replay._continuous(meta, [first] * 2, rows * 2))
    with pytest.raises(ValueError, match="continuous"):
        list(replay._continuous(dict(meta, frames=30), [first], rows))
    with pytest.raises(ValueError, match="wrong normal clip"):
        list(replay._continuous(dict(meta, source="wrong"), [first], rows))
