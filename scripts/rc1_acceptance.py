"""Offline evidence review for Argus RC1. Never loads weights, runs a detector or grants release."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/acceptance/argus-rc1"
LOCK = DOC / "candidate.lock.json"
SCOPE = "engineering_review_only"
TYPES = ("static_foreign", "projectile")
ROLES = ("train", "calibration", "normal", *TYPES)
SCENES = ("普通室内", "玻璃展示区", "强侧光窗边", "仓库或走廊", "人员活动区")
MIN_HOURS = 0.5
GAP = 60
WARMUP = 30


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def ident(value, name):
    require(
        isinstance(value, str)
        and value.strip()
        and value.strip().casefold() not in {"tbd", "unknown", "todo", "待填", "待定"},
        f"缺少有效的 {name}",
    )
    return value.strip()


def num(value, name, low=0, high=math.inf):
    require(
        type(value) in (float, int) and math.isfinite(value) and low <= value <= high,
        f"{name} 数值无效",
    )
    return value


def verify_zip(path, expected, embedded=None):
    with zipfile.ZipFile(path) as archive:
        entries = set(expected)
        if embedded is not None:
            entries.add("candidate-manifest.json")
            require(archive.read("candidate-manifest.json") == embedded, "内外清单不符")
        require(
            len(archive.infolist()) == len(entries) and set(archive.namelist()) == entries,
            "封存文件列表不符",
        )
        for name, digest in expected.items():
            with archive.open(name) as entry:
                require(
                    hashlib.file_digest(entry, "sha256").hexdigest() == digest, f"文件变更 {name}"
                )


def verify(lock, root=ROOT):
    original = root / ".local-validation/frozen-gpu-20261225/snapshot"
    rc = root / lock["archive"]
    for base, hashes in ((original, lock["old_snapshot"]), (rc, lock["sha256"])):
        for name, digest in hashes.items():
            require(sha(base / name) == digest, f"哈希不符 {base / name}")
    sums = "".join(f"{lock['sha256'][k]}  {k}\n" for k in ("manifest.json", "candidate.zip"))
    require((rc / "SHA256SUMS").read_text(encoding="ascii") == sums, "候选校验文件不符")
    old = read(original / "manifest.json")
    manifest = read(rc / "manifest.json")
    require(
        manifest["candidate"] == lock["candidate"]
        and lock["status"] == manifest["status"] == "FROZEN_OFFLINE_CANDIDATE"
        and lock["release_approved"] is False
        and manifest["release_approved"] is False
        and manifest["production_active"] is False
        and manifest["model"]["runtime"] == lock["runtime_sha256"]
        and manifest["model"]["model"] == lock["model_file_sha256"]
        and manifest["old_snapshot"] == lock["old_snapshot"]
        and len(manifest["files"]) == lock["files"],
        "候选身份不符",
    )
    verify_zip(original / "source.zip", old["source"])
    verify_zip(
        rc / "candidate.zip",
        {k: v["sha256"] for k, v in manifest["files"].items()},
        (rc / "manifest.json").read_bytes(),
    )
    return dict(
        candidate=lock["candidate"],
        candidate_entries=len(manifest["files"]),
        original_sources=len(old["source"]),
        integrity="verified",
        release_approved=False,
    )


def new_plan(lock):
    return dict(
        candidate=lock["candidate"],
        archive_sha256=lock["sha256"]["candidate.zip"],
        scenes=[
            dict(
                scene_id=f"S{i:02}",
                scenario=name,
                physical_view="",
                camera_id="",
                lighting="",
                independent_view_confirmed=False,
                clips=[
                    dict(
                        role=role,
                        session_id="",
                        video="",
                        original_capture=False,
                        started_utc="",
                        ended_utc="",
                        **({"labels": ""} if role not in ("train", "calibration") else {}),
                    )
                    for role in ROLES
                ],
            )
            for i, name in enumerate(SCENES, 1)
        ],
    )


def instant(value):
    stamp = datetime.fromisoformat(ident(value, "采集时间"))
    require(stamp.tzinfo is not None, "采集时间须写时区")
    return stamp.astimezone(timezone.utc)


def media(path):
    # Probe only. Strict decoding and the production evidence checks remain separate.
    import av

    with av.open(str(path)) as inp:
        require(len(inp.streams.video) == 1, "每个片段需要一个视频流")
        st = inp.streams.video[0]
        require((st.width, st.height) == (1920, 1080), "RC1 固定分尺度模型仅验收原生 1920×1080")
        fps = float(st.average_rate or 0)
        require(fps >= 59, "RC1 采集目标为 60 FPS，实测须至少 59 FPS")
        seconds = float(st.duration * st.time_base) if st.duration else (inp.duration or 0) / 1e6
        return dict(source_fps=fps, seconds=num(seconds, "媒体时长", 0.001))


def local_file(folder, value):
    path = (folder / ident(value, "文件路径")).resolve(strict=True)
    require(path.is_file(), f"路径不是文件 {path}")
    return path


def ranges(labels, role, duration):
    events = {}
    ignored = []
    for r in labels["ignore_ranges"]:
        a = num(r["start_sec"], "忽略起点", 0, duration)
        b = num(r["end_sec"], "忽略终点", 0, duration)
        require(b > a and all(b <= x or a >= y for x, y in ignored), "忽略段无效或重叠")
        ignored.append((a, b))
    for r in labels["positive_ranges"]:
        a = num(r["start_sec"], "标注起点", WARMUP, duration)
        b = num(r["end_sec"], "标注终点", WARMUP, duration)
        key = ident(r["label"], "物品编号")
        require(
            b > a and key not in events and not any(a < y and b >= x for x, y in ignored),
            f"标注无效、编号重复或穿过忽略段 {key}",
        )
        require(role != "static_foreign" or b - a >= 3, "静态承诺范围要求稳定可见 3 秒")
        events[key] = [a, b]
    require(
        (role == "normal" and not events) or (role in TYPES and events), f"{role} 与正例标注不相符"
    )
    valid = duration - WARMUP - sum(max(0, b - max(WARMUP, a)) for a, b in ignored)
    require(valid > 0, "有效时长为零")
    return dict(events=events, ignored=ignored, valid_seconds=valid)


def preflight(plan, folder, lock):
    require(
        plan["candidate"] == lock["candidate"]
        and plan["archive_sha256"] == lock["sha256"]["candidate.zip"],
        "方案没有绑定本候选包",
    )
    require(len(plan["scenes"]) >= 5, "独立物理场景不足 5 个")
    require(set(SCENES) <= {s["scenario"] for s in plan["scenes"]}, "未覆盖全部五类场景")
    cameras = {v.casefold() for v in lock["excluded_camera_ids"]}
    sessions = {v.casefold() for v in lock["excluded_sessions"]}
    files = set(lock["excluded_video_sha256"])
    views = set()
    ids = set()
    roster = []
    for scene in plan["scenes"]:
        sid = ident(scene["scene_id"], "场景编号")
        view = ident(scene["physical_view"], "现场机位")
        camera = ident(scene["camera_id"], "机位 ID")
        require(
            sid.casefold() not in ids
            and view.casefold() not in views
            and camera.casefold() not in cameras,
            f"{sid} 使用历史或重复的机位/编号",
        )
        require(scene["independent_view_confirmed"] is True, f"{sid} 未核实独立性")
        for name in ("scenario", "lighting"):
            ident(scene[name], name)
        ids.add(sid.casefold())
        views.add(view.casefold())
        cameras.add(camera.casefold())
        clips = scene["clips"]
        require({c["role"] for c in clips} == set(ROLES), f"{sid} 缺少数据分区或分区名错误")
        spans = []
        for c in clips:
            role = c["role"]
            session = ident(c["session_id"], "会话 ID")
            require(session.casefold() not in sessions, f"历史或重复会话 {session}")
            sessions.add(session.casefold())
            require(c["original_capture"] is True, "拒绝合成、裁片、转码和分段复用")
            start, end = instant(c["started_utc"]), instant(c["ended_utc"])
            require(
                end > start and all(end <= a or start >= b for a, b, _ in spans),
                f"{sid} 采集区间无效或重叠",
            )
            spans.append((start, end, role))
            path = local_file(folder, c["video"])
            digest = sha(path)
            require(digest not in files, f"历史或重复素材 {path.name}")
            files.add(digest)
            item = dict(
                scene_id=sid,
                camera_id=camera,
                session_id=session,
                role=role,
                video_sha256=digest,
                **media(path),
            )
            require(
                abs((end - start).total_seconds() - item["seconds"]) <= 2,
                f"{session} 登记时长与媒体时长相差超过 2 秒",
            )
            if role not in ("train", "calibration"):
                label = local_file(folder, c["labels"])
                item.update(labels_sha256=sha(label), **ranges(read(label), role, item["seconds"]))
            roster.append(item)
        require(
            max(b for _, b, k in spans if k in ("train", "calibration"))
            <= min(a for a, _, k in spans if k not in ("train", "calibration")),
            f"{sid} 背景建库或校准使用了未来数据",
        )
    return roster


def review_form(roster, lock, frozen_hash):
    return dict(
        candidate=lock["candidate"],
        roster_sha256=frozen_hash,
        reviewer="",
        runtime_sha256=lock["runtime_sha256"],
        backend="",
        fallback=None,
        evidence_complete=False,
        scope=SCOPE,
        sessions=[
            dict(
                session_id=r["session_id"],
                video_sha256=r["video_sha256"],
                evidence_file="",
                effective_fps=None,
                scene_guard_coverage=None,
                annotation_coverage=None,
                raw_alert_count=None,
                alerts=[],
            )
            for r in roster
            if r["role"] not in ("train", "calibration")
        ],
    )


def grade_clip(row, reviewed, seen):
    """Use human-reviewed, traceable alert-to-label assignments, never infer them from boxes."""
    role = row["role"]
    require(row["video_sha256"] == reviewed["video_sha256"], "录像未绑定")
    fps = num(reviewed["effective_fps"], "有效分析 FPS")
    require(
        (59 if role == "projectile" else 10) <= fps <= row["source_fps"] + 0.1,
        "有效分析帧率不足或超过源帧率",
    )
    require(num(reviewed["scene_guard_coverage"], "场景覆盖率", 0, 1) >= 0.99, "场景覆盖不足")
    if role in TYPES:
        require(num(reviewed["annotation_coverage"], "标注覆盖率", 0, 1) >= 0.99, "标注覆盖不足")
    alerts = reviewed["alerts"]
    require(
        type(reviewed["raw_alert_count"]) is int and reviewed["raw_alert_count"] == len(alerts),
        "告警数量与导出不符",
    )
    matches = defaultdict(list)
    false_events = defaultdict(list)
    skipped = 0
    for a in alerts:
        key = ident(a["alert_id"], "告警 ID")
        require(key not in seen, "告警 ID 重复或被多个目标共用")
        seen.add(key)
        t = num(a["at_s"], "告警时间", 0, row["seconds"])
        if t < WARMUP or any(lo <= t < hi for lo, hi in row["ignored"]):
            skipped += 1
            continue
        ident(a["evidence"], "告警证据引用")
        kind = ident(a["kind"], "告警类别")
        label = a.get("matched_label")
        if label is not None:
            require(label in row["events"], "不在封存的标注清单")
            lo, hi = row["events"][label]
            if kind == role and a.get("location_verified") is True and lo <= t <= hi:
                matches[label].append(t - lo)
                continue
        incident = ident(a["incident_key"], "未匹配告警的事件编号")
        false_events[(kind, ident(a["zone_id"], "区域"), incident)].append(t)
    delays = [min(ds) for ds in matches.values()]
    extra = sum(len(ds) - 1 for ds in matches.values())
    false_count = 0
    for times in false_events.values():
        ordered = sorted(times)
        clusters = 1 + sum(b - a > GAP for a, b in zip(ordered, ordered[1:]))
        false_count += clusters
        extra += len(ordered) - clusters
    return dict(
        role=role,
        normal_s=row["valid_seconds"] if role == "normal" else 0,
        fp=false_count if role == "normal" else 0,
        unmatched_on_positive=false_count if role != "normal" else 0,
        delays=sorted(delays),
        fn=sorted(set(row["events"]) - set(matches)),
        ignored_alerts=skipped,
        eligible_alerts=len(alerts) - skipped,
        extra=extra,
    )


def summarize(rows, normal_min_hours):
    total = sum(v["eligible_alerts"] for v in rows)
    extras = sum(v["extra"] for v in rows)
    hours = sum(v["normal_s"] for v in rows) / 3600
    false = sum(v["fp"] for v in rows)
    incomplete = []
    failures = []
    metrics = {}
    if hours < normal_min_hours:
        incomplete.append("normal_hours")
    if hours and false / hours > 0.2:
        failures.append("fp_per_hour")
    if total and extras / total > 0.02:
        failures.append("duplicate_rate")
    for name, bound in (("static_foreign", 5), ("projectile", 1)):
        selected = [v for v in rows if v["role"] == name]
        delays = sorted(d for v in selected for d in v["delays"])
        missed = sum(len(v["fn"]) for v in selected)
        n = len(delays) + missed
        p95 = delays[math.ceil(0.95 * len(delays)) - 1] if delays else None
        metrics[name] = dict(
            truth=n, tp=len(delays), fn=missed, recall=len(delays) / n if n else None, p95_s=p95
        )
        if n < 20:
            incomplete.append(name + "_count")
        if n and len(delays) / n < 0.95:
            failures.append(name + "_recall")
        if p95 is not None and p95 > bound:
            failures.append(name + "_p95")
    truth = sum(v["truth"] for v in metrics.values())
    hits = sum(v["tp"] for v in metrics.values())
    if truth and hits / truth < 0.95:
        failures.append("overall_recall")
    return dict(
        classes=metrics,
        overall_recall=hits / truth if truth else None,
        normal_hours=hours,
        fp_events=false,
        fp_per_hour=false / hours if hours else None,
        extra=extras,
        alerts=total,
        duplicate_rate=extras / total if total else None,
        incomplete=incomplete,
        failed=failures,
    )


def reconcile(row, reviewed, review, folder, used):
    """Cross-check the operator export before considering the reviewer's assignments."""
    evidence = local_file(folder, reviewed["evidence_file"])
    digest = sha(evidence)
    require(digest not in used, "禁止复用输入文件或其他会话的证据")
    used.add(digest)
    raw = read(evidence)
    require(
        isinstance(raw, dict) and raw.get("schema") == "argus.rc1-alert-export.v1",
        "需要独立的告警导出",
    )
    expected = {
        **{
            k: review[k]
            for k in ("candidate", "runtime_sha256", "roster_sha256", "backend", "fallback")
        },
        **{k: row[k] for k in ("session_id", "camera_id", "video_sha256")},
        **{k: reviewed[k] for k in ("effective_fps", "scene_guard_coverage", "raw_alert_count")},
    }
    require(
        all(raw[k] == v for k, v in expected.items()) and raw["fallback"] is False,
        "原始导出与会话、版本或运行数据不符",
    )
    require(
        isinstance(raw["alerts"], list) and len(raw["alerts"]) == len(reviewed["alerts"]),
        "复核表遗漏或增加了告警",
    )
    fields = ("alert_id", "at_s", "kind", "zone_id", "incident_key", "evidence")
    for original, checked in zip(raw["alerts"], reviewed["alerts"], strict=True):
        require(all(original[k] == checked[k] for k in fields), "原始告警与复核记录不符")
    trace = local_file(evidence.parent, raw["trace_file"])
    trace_digest = sha(trace)
    require(
        trace.stat().st_size > 0
        and trace_digest == raw["trace_sha256"]
        and trace_digest not in used,
        "原始运行日志为空、重复或已改变",
    )
    used.add(trace_digest)
    return dict(evidence_sha256=digest, trace_sha256=trace_digest)


def score(roster, review, folder, lock):
    require(review["scope"] == SCOPE, "复核用途不符")
    require(
        review["candidate"] == lock["candidate"]
        and review["runtime_sha256"] == lock["runtime_sha256"],
        "候选或模型身份不符",
    )
    ident(review["reviewer"], "复核人")
    require(
        review["backend"] == "torch-cuda"
        and review["fallback"] is False
        and review["evidence_complete"] is True,
        "运行后端或证据不完整",
    )
    sessions = {x["session_id"]: x for x in review["sessions"]}
    expected = {x["session_id"] for x in roster if x["role"] not in ("train", "calibration")}
    require(
        len(sessions) == len(review["sessions"]) and set(sessions) == expected,
        "评估会话缺失、重复或额外",
    )
    seen = set()
    used = {x[k] for x in roster for k in ("video_sha256", "labels_sha256") if k in x}
    by_scene = defaultdict(list)
    by_clip = {}
    for row in roster:
        key = row["session_id"]
        if key not in expected:
            continue
        r = sessions[key]
        bindings = reconcile(row, r, review, folder, used)
        record = grade_clip(row, r, seen)
        record.update(bindings)
        by_clip[key] = record
        by_scene[row["scene_id"]].append(record)
    scene_reports = {k: summarize(v, MIN_HOURS) for k, v in by_scene.items()}
    pooled = summarize(list(by_clip.values()), 2)
    reports = [pooled, *scene_reports.values()]
    state = (
        "INSUFFICIENT"
        if any(s["incomplete"] for s in reports)
        else "BELOW_TARGET"
        if any(s["failed"] for s in reports)
        else "POINT_TARGETS_MET"
    )
    return dict(
        candidate=lock["candidate"],
        scope=SCOPE,
        release_approved=False,
        state=state,
        pooled=pooled,
        scenes=scene_reports,
        sessions=by_clip,
        remaining=[
            "manual evidence reconciliation",
            "real-time throughput",
            "trusted soak >=72h",
            "production evidence and independent approval",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "init", "seal", "score"))
    parser.add_argument("--work", type=Path, help="Separate evidence directory for one campaign")
    args = parser.parse_args()
    lock = read(LOCK)
    if args.action == "verify":
        print(json.dumps(verify(lock), ensure_ascii=False))
        return 0
    if args.work is None:
        parser.error("specify --work")
    folder = args.work.resolve()
    require(
        not any(
            folder.is_relative_to(ROOT / p)
            for p in (
                lock["archive"],
                ".local-validation/frozen-gpu-20261225",
                ".local-validation/patchcore-adjacent-20261225",
            )
        ),
        "禁止写入封存或实验目录",
    )
    plan = folder / "plan.json"
    frozen = folder / "roster.json"
    form = folder / "review.json"
    if args.action == "init":
        folder.mkdir(parents=True, exist_ok=True)
        require(
            not any(p.exists() for p in (plan, frozen, form, folder / "score.json")),
            "请使用新的批次目录",
        )
        write(plan, new_plan(lock))
        print("DRAFT", plan)
        return 0
    data = read(plan)
    roster = preflight(data, folder, lock)
    verify(lock)
    payload = dict(
        candidate=lock["candidate"],
        plan_sha256=sha(plan),
        lock_sha256=sha(LOCK),
        evaluator_sha256=sha(Path(__file__)),
        clips=roster,
    )
    if args.action == "seal":
        require(not any(p.exists() for p in (frozen, form, folder / "score.json")), "批次已封存")
        write(frozen, payload)
        write(form, review_form(roster, lock, sha(frozen)))
        print("ROSTER_SEALED", sha(frozen))
        return 0
    require(read(frozen) == json.loads(json.dumps(payload)), "计划、输入、标注、规则或候选发生改变")
    review = read(form)
    require(review["roster_sha256"] == sha(frozen), "复核记录与清单不匹配")
    report = score(roster, review, folder, lock)
    report.update(roster_sha256=sha(frozen), review_sha256=sha(form))
    write(folder / "score.json", report)
    print(report["state"], "review only")
    return 0 if report["state"] == "POINT_TARGETS_MET" else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, TypeError, OverflowError, zipfile.BadZipFile) as e:
        print(f"BLOCKED {e}", file=sys.stderr)
        sys.exit(2)
