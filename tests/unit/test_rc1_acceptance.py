"""Offline RC1 bookkeeping only. All clip metadata in these tests is artificial."""

import sys
from zipfile import ZipFile

import pytest

from scripts import rc1_acceptance as rc


@pytest.fixture
def lock():
    return rc.read(rc.LOCK)


@pytest.fixture
def plan(tmp_path, monkeypatch, lock):
    monkeypatch.setattr(rc, "media", lambda p: {"source_fps": 60, "seconds": 1830})
    data = rc.new_plan(lock)
    for i, scene in enumerate(data["scenes"]):
        scene.update(
            physical_view=f"view{i}",
            camera_id=f"cam{i}",
            lighting="day",
            independent_view_confirmed=True,
        )
        for j, clip in enumerate(scene["clips"]):
            name = f"mock-{i}-{j}"
            clip.update(
                session_id=name,
                video=name,
                original_capture=True,
                started_utc=f"2026-11-01T0{j}:00:00Z",
                ended_utc=f"2026-11-01T0{j}:30:30Z",
            )
            (tmp_path / name).write_text(name)
            if "labels" in clip:
                clip["labels"] = f"{name}.json"
                events = (
                    []
                    if clip["role"] == "normal"
                    else [
                        dict(start_sec=t, end_sec=t + 6, label=str(t)) for t in range(30, 230, 10)
                    ]
                )
                rc.write(tmp_path / clip["labels"], dict(positive_ranges=events, ignore_ranges=[]))
    return data


def alarm(k, t, kind="projectile", label=None):
    return dict(
        alert_id=str(k),
        at_s=t,
        kind=kind,
        matched_label=label,
        location_verified=True,
        zone_id="door",
        incident_key="reflection",
        evidence=f"trace-{k}",
    )


def grade(alarms, role="normal", events=None, **updates):
    row = dict(
        video_sha256="x",
        role=role,
        seconds=300,
        valid_seconds=260,
        source_fps=60,
        events=events or {},
        ignored=[(40, 50)],
    )
    review = dict(
        video_sha256="x",
        effective_fps=60,
        scene_guard_coverage=1,
        annotation_coverage=1,
        raw_alert_count=len(alarms),
        alerts=alarms,
    )
    review.update(updates)
    return rc.grade_clip(row, review, set())


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("camera", "机位"),
        ("view", "机位"),
        ("session", "会话"),
        ("video", "素材"),
        ("historical", "素材"),
        ("overlap", "重叠"),
        ("late", "未来"),
        ("source", "合成"),
        ("missing", "分区"),
        ("few", "不足"),
        ("scenario", "五类场景"),
        ("short", "登记时长"),
        ("independence", "独立性"),
    ],
)
def test_preflight_rejects_leakage(plan, tmp_path, lock, bad, reason):
    scene = plan["scenes"][0]
    clips = scene["clips"]
    if bad == "camera":
        scene["camera_id"] = "CAM_01"
    elif bad == "view":
        scene["physical_view"] = "VIEW1"
    elif bad == "session":
        clips[0]["session_id"] = lock["excluded_sessions"][0]
    elif bad == "video":
        clips[1]["video"] = clips[0]["video"]
    elif bad == "historical":
        lock["excluded_video_sha256"].append(rc.sha(tmp_path / clips[3]["video"]))
    elif bad == "overlap":
        clips[1]["started_utc"] = clips[0]["started_utc"]
    elif bad == "scenario":
        scene["scenario"] = rc.SCENES[1]
    elif bad == "short":
        clips[0]["ended_utc"] = "2026-11-01T00:00:01Z"
    elif bad == "late":
        clips[0].update(started_utc="2026-11-02T01:00:00Z", ended_utc="2026-11-02T01:30:30Z")
    elif bad == "source":
        clips[0]["original_capture"] = False
    elif bad == "missing":
        clips.pop()
    elif bad == "few":
        plan["scenes"].pop()
    else:
        scene["independent_view_confirmed"] = False
    with pytest.raises(ValueError, match=reason):
        rc.preflight(plan, tmp_path, lock)


def test_ignore_and_warmup_count_once():
    labels = dict(ignore_ranges=[dict(start_sec=20, end_sec=40)], positive_ranges=[])
    assert rc.ranges(labels, "normal", 80)["valid_seconds"] == 40
    labels["positive_ranges"] = [dict(start_sec=35, end_sec=41, label="x")]
    with pytest.raises(ValueError, match="忽略段"):
        rc.ranges(labels, "projectile", 80)


def test_gap_is_inclusive_and_per_incident():
    alarms = [alarm(i, t) for i, t in enumerate([28, 40, 50, 110, 170, 231, 232])]
    alarms[-1]["zone_id"] = "window"
    result = grade(alarms[::-1])
    assert (result["ignored_alerts"], result["fp"], result["extra"]) == (2, 3, 2)


def test_wrong_class_location_and_time_cannot_cover_adjacent_target():
    alarms = [
        alarm(1, 31, label="a"),
        alarm(2, 30.5, label="a"),
        alarm(3, 31, "static_foreign", "b"),
        alarm(4, 32, label="b"),
        alarm(5, 37, label="b"),
    ]
    alarms[3]["location_verified"] = False
    result = grade(alarms, "projectile", {"a": [30, 36], "b": [30, 36]})
    assert result["delays"] == [0.5]
    assert result["fn"] == ["b"]
    assert result["unmatched_on_positive"] == 2 and result["fp"] == 0
    with pytest.raises(ValueError, match="共用"):
        grade([alarm(1, 35), alarm(1, 35)])


@pytest.mark.parametrize(
    "bad",
    [
        {"effective_fps": 58.99},
        {"effective_fps": 65},
        {"scene_guard_coverage": 0.98},
        {"raw_alert_count": 1},
        {"annotation_coverage": 0.98},
        {"effective_fps": float("nan")},
    ],
)
def test_invalid_review_blocked(bad):
    with pytest.raises(ValueError):
        grade([], "projectile", {"a": [30, 37]}, **bad)


def test_metrics_null_denominators_and_p95():
    empty = rc.summarize([], 2)
    assert empty["overall_recall"] is empty["fp_per_hour"] is empty["duplicate_rate"] is None
    assert len(empty["incomplete"]) == 3
    row = grade([], "projectile")
    row["delays"] = [1] * 19 + [8]
    r = rc.summarize([row], 0.5)
    assert r["classes"]["projectile"]["p95_s"] == 1
    assert "projectile_p95" not in r["failed"]
    row["delays"][18] = 1.001
    assert "projectile_p95" in rc.summarize([row], 0.5)["failed"]


def test_point_limits_inclusive():
    row = grade([])
    row.update(normal_s=18000, fp=1, extra=1, eligible_alerts=50)
    pos = grade([], "static_foreign")
    pos.update(delays=[5] * 19, fn=["miss"])
    assert not rc.summarize([row, pos], 2)["failed"]
    row.update(normal_s=17999, eligible_alerts=49)
    pos.update(fn=["miss", "miss2"])
    assert set(rc.summarize([row, pos], 2)["failed"]) == {
        "static_foreign_recall",
        "overall_recall",
        "fp_per_hour",
        "duplicate_rate",
    }


def test_zip_mismatch(tmp_path):
    p = tmp_path / "fake.zip"
    with ZipFile(p, "w") as z:
        z.writestr("test", b"original")
    with pytest.raises(ValueError, match="文件变更"):
        rc.verify_zip(p, {"test": "invalid"})
    with pytest.raises(ValueError, match="列表"):
        rc.verify_zip(p, {"absent": "invalid"})


def test_offline_campaign_cannot_approve_release(plan, lock, tmp_path, monkeypatch):
    def run(action):
        monkeypatch.setattr(sys, "argv", [str(rc.__file__), action, "--work", str(tmp_path)])
        return rc.main()

    monkeypatch.setattr(rc, "verify", lambda lock: None)
    rc.write(tmp_path / "plan.json", plan)
    assert run("seal") == 0
    with pytest.raises(ValueError, match="已封存"):
        run("seal")
    review = rc.read(tmp_path / "review.json")
    roster = rc.read(tmp_path / "roster.json")["clips"]
    review.update(reviewer="fixture", evidence_complete=True, backend="torch-cuda", fallback=False)
    for s in review["sessions"]:
        key = s["session_id"]
        row = next(r for r in roster if r["session_id"] == key)
        alerts = [alarm(f"{key}-{t}", int(t) + 1, row["role"], t) for t in row["events"]]
        s.update(
            effective_fps=60,
            scene_guard_coverage=0.99,
            annotation_coverage=0.99,
            raw_alert_count=len(alerts),
            alerts=alerts,
            evidence_file=f"{key}.export.json",
        )
        trace = tmp_path / f"{key}.trace"
        trace.write_text(f"fixture trace {key}")
        rc.write(
            tmp_path / s["evidence_file"],
            {
                "schema": "argus.rc1-alert-export.v1",
                **{
                    k: review[k]
                    for k in ("candidate", "runtime_sha256", "roster_sha256", "backend", "fallback")
                },
                **{
                    k: s[k]
                    for k in (
                        "session_id",
                        "video_sha256",
                        "effective_fps",
                        "scene_guard_coverage",
                        "raw_alert_count",
                    )
                },
                "camera_id": row["camera_id"],
                "trace_file": trace.name,
                "trace_sha256": rc.sha(trace),
                "alerts": [
                    {
                        k: a[k]
                        for k in ("alert_id", "at_s", "kind", "incident_key", "zone_id", "evidence")
                    }
                    for a in alerts
                ],
            },
        )
    for bad in (
        dict(fallback=True),
        dict(runtime_sha256="x"),
        dict(sessions=review["sessions"][1:]),
        dict(scope="release"),
        dict(backend="cpu"),
    ):
        with pytest.raises(ValueError):
            rc.score(roster, review | bad, tmp_path, lock)
    form = tmp_path / "review.json"
    form.unlink()
    rc.write(form, review)
    assert run("score") == 0
    result = rc.read(tmp_path / "score.json")
    assert result["state"] == "POINT_TARGETS_MET" and result["release_approved"] is False
    # One failing scene cannot hide behind the pooled average.
    affected = review["sessions"][1]
    for a in affected["alerts"][:2]:
        a["location_verified"] = False
    result = rc.score(roster, review, tmp_path, lock)
    assert result["state"] == "BELOW_TARGET" and not result["pooled"]["failed"]
    assert "static_foreign_recall" in result["scenes"]["S01"]["failed"]
    affected["alerts"][0]["at_s"] += 1
    with pytest.raises(ValueError, match="原始告警"):
        rc.score(roster, review, tmp_path, lock)
    affected["alerts"].pop(0)
    with pytest.raises(ValueError, match="复核表遗漏"):
        rc.score(roster, review, tmp_path, lock)
    affected["evidence_file"] = affected["session_id"]
    with pytest.raises(ValueError, match="复用"):
        rc.score(roster, review, tmp_path, lock)
    (tmp_path / "mock-0-2.trace").write_text("changed")
    with pytest.raises(ValueError, match="原始运行日志"):
        rc.score(roster, review, tmp_path, lock)
    with (tmp_path / "mock-0-2.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="发生改变"):
        run("score")
