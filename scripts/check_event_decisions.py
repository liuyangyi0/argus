"""Check causal event decisions on paired fast, normal and static recordings.

Inputs are raw paired replay logs and their material-review ledgers. Results
are research event proposals, never a delivery log or release authorization.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from argus.alerts.event_decision import MultiFrameDecisions, reports
from argus.alerts.projectile_incidents import ProjectileIncidents
from argus.prefilter.material_glint import _motion, _pane
from argus.prefilter.motion_scale import reference_factors

if __package__:
    from .check_all_pass_regression import check_all_replay
    from .check_fast_pass_regression import FIXTURE, _inventory, _match
    from .check_material_routing_regression import check_suite
    from .check_static_history_regression import BASELINE as STATIC, _matches, check_anchors
else:
    from check_all_pass_regression import check_all_replay
    from check_fast_pass_regression import FIXTURE, _inventory, _match
    from check_material_routing_regression import check_suite
    from check_static_history_regression import BASELINE as STATIC, _matches, check_anchors


def _read(path):
    return json.loads(path.read_bytes())


def _rows(path):
    with path.open(encoding="utf8") as f:
        yield from map(json.loads, f)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _review_rows(path, static):
    grouped = defaultdict(list)
    if static:
        for r in _read(path):
            grouped[r["i"]].append(dict(i=r["i"], alert=r["alert"], **r["decision"]))
    else:
        for r in _rows(path):
            grouped[r["i"]].append(r)
    return grouped


def _observations(kind, raw, prefix):
    if kind == "static":
        for row in _rows(raw / "timeline.jsonl"):
            yield (row["i"], row["primary"], row["alerts"], row["usable"], row["sampled"], None)
        return
    meta = _read(raw / f"{prefix}.json")
    diag = _rows(raw / f"{prefix}-diagnostics.jsonl")
    recorder = None
    if meta.get("event_evidence"):
        recorder = _rows(raw / f"{prefix}-events.jsonl")
    main, shadow = (_rows(raw / f"{prefix}-{suffix}.jsonl") for suffix in ("old", "new"))
    for d in diag:
        i = d["i"]
        event = None
        if recorder is not None:
            event = next(recorder, None)
            _require(
                event
                and event["i"] == i
                and abs(event["timestamp"] - i / 30) < 1e-6
                and event["outcome"] == d["outcome"]
                and event["shadow_state"] == d["shadow"]
                and event["shadow"] is not None
                and event["main"]["stream"] == event["shadow"]["stream"],
                f"incomplete runtime evidence at {i}",
            )
        if d["part"] == "warmup":
            continue
        a, b = next(main, None), next(shadow, None)
        _require(a and b and a["i"] == i == b["i"], f"unpaired frame {i}")
        _require(
            d["outcome"] in ("normal", "alert", "blocked") and not d["shadow"].startswith("error:"),
            f"unusable replay outcome at {i}",
        )
        yield i, a["alerts"], b["alerts"], d["outcome"] != "blocked", True, event
    for stream in (main, shadow, recorder):
        if stream is not None:
            _require(next(stream, None) is None, "extra input frame")


def _valid_primary_veto(record, background, size):
    route = record["route"]
    alert = record["alert"]
    reason = record["reason"]
    if (
        record["keep"] is not False
        or alert["type"] != "projectile"
        or alert["boxes"] != [route["bbox"]]
        or len(alert["objects"]) != 1
    ):
        return False
    obj = alert["objects"][0]
    points = obj["trajectory_points"]
    scale = reference_factors((size[1], size[0]))
    speed = _motion(points, scale)
    if (
        obj["bbox"] != route["bbox"]
        or obj.get("class_name") != "fast_projectile"
        or obj.get("object_safety_alert_contributed") is not False
        or obj.get("recovery_origin") or obj.get("shadow_origin")
        or speed is None or len(points) > (2 if background else 1)
    ):
        return False
    if len(points) == 2:
        limit = 1440 if reason == "background_light_continuation" else 720
        if speed >= limit or obj["speed_px_per_sec"] * min(scale) >= 1440:
            return False
    if reason in {"glass_glint", "companion_glint", "repeated_glint"}:
        return bool(_pane(route))
    if not background or record.get("lighting_samples", 0) < 3:
        return False
    if reason == "background_stationary_contrast":
        return (
            route["material"] == "ordinary" and route["coarse"] == route["fine"] == 0
            and record["previous_overlap_frames"] >= 3 and record["mean_frame_change"] <= 16
        )
    if record.get("bright_pixels", 0) < 10:
        return False
    if reason == "background_settled_highlight":
        return route["material"] in ("glass", "boundary") and record["mean_frame_change"] <= 5
    return (
        bool(_pane(route)) and record.get("pane") == _pane(route)
        and (reason in {"background_highlight_restored", "background_light_continuation"}
             or (reason == "background_highlight_edge" and record["previous_overlap_frames"] >= 1))
    )


def _check_online(lane, alerts, decisions, i, *, background=False, size=(1920, 1080)):
    """Verify both actual pipeline lanes against the portable decision engine."""
    runtime = lane["events"]
    grades = lane.get("grades")
    linked = lane.get("merged_before_delivery", [])
    glints = lane.get("glints_before_delivery", [])
    _require(
        all(_valid_primary_veto(r, background, size) for r in glints),
        f"invalid primary glint evidence at {i}",
    )
    _require(
        all(
            r["id"] == r["alert"]["id"]
            and r["alert"]["type"] == "projectile"
            and r["first_frame"] < i
            and r["first_id"] != r["id"]
            for r in linked
        ),
        f"invalid pre-delivery association at {i}",
    )
    _require(
        isinstance(grades, list)
        and all(bool(g["alert_id"]) != bool(g["suppression"]) for g in grades),
        f"invalid grade evidence at {i}",
    )
    _require(
        Counter((g["alert_id"], g["type"], g["zone"]) for g in grades if g["alert_id"])
        == Counter(
            (a["id"], a["type"], a["zone_id"])
            for a in [*alerts, *(r["alert"] for r in linked + glints)]
        ),
        f"grade/report mismatch at {i}",
    )
    _require(len(runtime) == len(alerts), f"missing runtime report at {i}")
    for live, a, d in zip(runtime, alerts, decisions, strict=True):
        # Historical primary exports omit anomaly heatmap support.
        data = live["alert"].copy()
        if "map_support" not in a:
            data.pop("map_support", None)
        _require(
            data == a
            and all(live[k] == d[k] for k in ("action", "event_id", "first_frame", "reason")),
            f"runtime mismatch at {i}",
        )


def _check_frozen_matches(matches, deadlines, lane):
    by_id = {item["id"]: item["first_match"] for item in matches}
    for target, limit in deadlines.items():
        first = by_id.get(target)
        _require(first is not None and first <= limit, f"{lane} lost or delayed {target}")


def _replay_delivery(groups, lane, alerts, i):
    """Recompute associations from all graded inputs, including removed reports."""
    records = lane.get("merged_before_delivery", [])
    raw = [a for a in alerts if a["type"] == "projectile"]
    # Single-point glass rejections occurred after grouping and cannot absorb a track.
    raw += [r["alert"] for r in lane.get("glints_before_delivery", [])]
    linked = [r["alert"] for r in records]
    retained, links = groups.group(raw + linked, frame=i, timestamp=i / 30, shape=(1080, 1920))
    _require(
        retained == raw
        and links == [{k: v for k, v in r.items() if k != "alert"} for r in records],
        f"pre-delivery replay mismatch at {i}",
    )
    return len(links)


def _static_anchors(source_events, selected, anchors, lane):
    retained = []
    for anchor in anchors:
        i = anchor["frame"]
        hits = [a for a in source_events.get(i, []) if _matches(dict(i=i, alert=a), anchor)]
        _require(
            len(hits) == 1 and hits[0] in selected.get(i, []),
            f"{lane} lost or ambiguous static target {anchor['id']}",
        )
        retained.append(anchor["id"])
    return retained


def check_normal_glints(source, frames, delivered, rejected, *, corroborated=False, background=False):
    """Check the fixed recording by frame and box, never by generated alert ID."""
    name = "primary_background_baseline.json" if corroborated else "primary_glint_baseline.json"
    fixed = _read(FIXTURE.parent / name)
    _require(source == fixed["source"] and frames == fixed["frames"], "wrong normal clip")
    expected = Counter((i, tuple(b)) for i, b in fixed["projectiles"])
    start, end = fixed["review_frames"]
    removed = Counter(rejected)
    retained = Counter(delivered)
    _require(removed + retained == expected, "changed pre-review normal projectiles")
    if background:
        _require(not retained, "background regression left a normal projectile")
    elif corroborated:
        _require(not removed, "changed control decisions for corroborated projectiles")
    else:
        _require(not any(start <= i < end for i, _ in retained), "glass burst returned")
    return dict(before=sum(expected.values()), after=sum(retained.values()),
                rejected=sum(removed.values()), burst_before=sum(
                    count for (i, _), count in expected.items() if start <= i < end
                ), burst_after=sum(
                    count for (i, _), count in retained.items() if start <= i < end
                ))


def compare(kind, raw, reviewed, out):
    """Use the same engine on primary, unfiltered peer and reviewed peer."""
    static = kind == "static"
    prefix = "negfast" if kind == "normal" else "fast"
    source = _read(reviewed / "summary.json")["video" if static else "sha256"]
    reviews = _review_rows(
        reviewed / "dms-decisions.json" if static else reviewed / "decisions.jsonl", static
    )
    if static:
        forced = _review_rows(reviewed / "forced-decisions.json", True)
    else:
        meta = _read(raw / f"{prefix}.json")
        _require(
            meta["source"] == source
            and meta["processed_size"] == [1920, 1080]
            and meta["failures"] == 0,
            "unexpected source or resolution",
        )
    if kind == "fast":
        fixture = _read(FIXTURE)
        diag, _ = _inventory(raw, fixture)
        baseline = check_all_replay(reviewed / "after")
        expected = iter(diag)
    else:
        expected = iter(range(35999 if static else 54000))
    lanes = ["main", "shadow", "reviewed"]
    if static:
        lanes.append("forced")
    engines = {name: MultiFrameDecisions() for name in lanes}
    counts = {name: Counter() for name in lanes}
    before = {name: Counter() for name in lanes}
    after = {name: Counter() for name in lanes}
    kept = {name: {} for name in lanes}
    original = {name: {} for name in ("main", "shadow")}
    seen = {name: set() for name in ("main", "shadow")}
    groups = ProjectileIncidents()
    primary = not static and meta.get("primary_recovery", False)
    if primary:
        _require(meta.get("event_evidence"), "missing primary event evidence")
    frames = checked = merged = glints = 0
    check_glass = kind == "normal" and meta.get("primary_glints", False)
    retained_boxes, rejected_boxes = [], []
    links = []
    with gzip.open(out / f"{kind}.jsonl.gz", "xt", encoding="utf8", compresslevel=3) as dest:
        for i, main, shadow, usable, sampled, event in _observations(kind, raw, prefix):
            _require(next(expected, None) == i, f"unexpected source frame {i}")
            row = dict(i=i, timestamp=i / 30, usable=usable, sampled=sampled)
            frames += 1
            checked += int(event is not None)
            if primary:
                if not usable:
                    groups.reset()
                removed = event["main"].get("glints_before_delivery", [])
                _require(not removed or meta.get("primary_glints"), "unexpected glass review")
                glints += len(removed)
                if check_glass:
                    for a in main:
                        if a["type"] == "projectile":
                            _require(len(a["boxes"]) == 1, f"ambiguous projectile at {i}")
                            retained_boxes.append((i, tuple(a["boxes"][0])))
                    rejected_boxes.extend((i, tuple(r["route"]["bbox"])) for r in removed)
                merged += _replay_delivery(groups, event["main"], main, i)
            for name in lanes:
                alerts = main if name == "main" else shadow
                if name in seen:
                    if alerts and kind != "normal":
                        original[name][i] = alerts
                    uids = {a["id"] for a in alerts}
                    _require(not uids.intersection(seen[name]), f"duplicate {name} ID at {i}")
                    seen[name].update(uids)
                review = None
                if name == "reviewed":
                    review = reviews.pop(i, [])
                if name == "forced":
                    review = forced.pop(i, [])
                decisions = engines[name].step(
                    alerts,
                    frame=i,
                    timestamp=i / 30,
                    shape=(1080, 1920),
                    stream=source,
                    usable=usable,
                    reviews=review,
                )
                if event and name in ("main", "shadow"):
                    _check_online(
                        event[name], alerts, decisions, i,
                        background=name == "main" and meta.get("primary_background", False),
                        size=meta.get("processed_size", (1920, 1080)),
                    )
                row[name] = decisions
                selected = reports(decisions)
                counts[name].update(d["action"] for d in decisions)
                before[name].update(
                    d["alert"]["type"] for d in decisions if d["action"] != "reject"
                )
                after[name].update(a["type"] for a in selected)
                if selected:
                    kept[name][i] = selected
                for d in decisions:
                    if d["action"] in ("merge", "upgrade"):
                        links.append(
                            dict(
                                lane=name,
                                i=i,
                                id=d["alert"]["id"],
                                reason=d["reason"],
                                parent=d["event_id"],
                                first=d["first_frame"],
                            )
                        )
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=dest)
    _require(
        next(expected, None) is None and not reviews and (not static or not forced),
        f"incomplete {kind} recording or unpaired reviews",
    )
    result = dict(
        source=source,
        frames=frames,
        checked_runtime_frames=checked,
        primary_merged_before_delivery=merged,
        primary_glints_before_delivery=glints,
        actions=counts,
        before=before,
        after=after,
        links=links,
    )
    if kind == "fast":
        matches = {}
        for name in lanes:
            events = {i: kept[name].get(i, []) for i in diag}
            matches[name] = [_match(item, diag, events) for item in fixture["passes"]]
        result["original_matches"] = {}
        primary_baseline = _read(FIXTURE.with_name("main_fast_baseline.json"))
        _require(primary_baseline["source"] == source, "wrong primary replay source")
        _check_frozen_matches(matches["main"], primary_baseline["first_match"], "main")
        if primary:
            _check_frozen_matches(
                matches["main"], {p["id"]: p["baseline"] for p in baseline["passes"]}, "main"
            )
        _check_frozen_matches(
            matches["shadow"], {p["id"]: p["baseline"] for p in baseline["passes"]}, "shadow"
        )
        for name, source_events in original.items():
            raw_by_frame = {i: source_events.get(i, []) for i in diag}
            raw_hits = [_match(p, diag, raw_by_frame) for p in fixture["passes"]]
            for old, new in zip(raw_hits, matches[name], strict=True):
                if old["first_match"] is not None:
                    _require(
                        old["first_match"] == new["first_match"]
                        and old["alert_id"] == new["alert_id"],
                        f"{name} lost or delayed {old['id']}",
                    )
            result["original_matches"][name] = raw_hits
        result["matches"] = matches
        result["hits"] = {
            k: sum(p["first_match"] is not None for p in v) for k, v in matches.items()
        }
        for old, new in zip(baseline["passes"], matches["reviewed"], strict=True):
            _require(
                old["first_match"] is not None
                and old["first_match"] == new["first_match"]
                and old["alert_id"] == new["alert_id"],
                f"changed first report {old['id']}",
            )
    if check_glass:
        result["normal_glints"] = check_normal_glints(
            source, frames, retained_boxes, rejected_boxes,
            corroborated=meta.get("native_scoring") == "corroborated",
            background=meta.get("primary_background", False),
        )
    if static:
        result["anchors"] = {}
        result["raw_anchors"] = {}
        for name, source_events in original.items():
            result["raw_anchors"][name] = _static_anchors(
                source_events, kept[name], _read(STATIC)["anchors"], name
            )
        for name, mask in (("reviewed", "dms"), ("forced", "forced")):
            rows = _read(reviewed / f"{mask}-decisions.json")
            for r in rows:
                r["kept"] = r["alert"] in kept[name].get(r["i"], [])
            anchors = check_anchors(rows, source)
            _require(anchors["passed"], f"{mask} lost static target: {anchors['lost']}")
            result["anchors"][name] = anchors
    return result


def check(normal, fast, static, output, *, normal_raw=None, fast_raw=None):
    def inputs(folder, prefix, raw):
        if raw is not None:
            return raw
        meta = _read(folder / "filtered" / f"{prefix}.json")
        return Path(meta["appearance_review"]["source_log"]).parent

    normal_raw = inputs(normal, "negfast", normal_raw)
    fast_raw = inputs(fast, "fast", fast_raw)
    baseline = check_suite(
        normal,
        fast,
        static,
        normal_input=normal_raw / "negfast-new.jsonl",
        fast_input=fast_raw / "fast-new.jsonl",
    )
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(schema="argus.event_comparison.v1", release=False, baseline=baseline)
    for k, raw, reviewed in [
        ("fast", fast_raw, fast),
        ("static", static.parent, static),
        ("normal", normal_raw, normal),
    ]:
        summary[k] = compare(k, raw, reviewed, output)
        print(k, summary[k]["after"], flush=True)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("normal", "fast", "static", "output"):
        parser.add_argument(name, type=Path)
    for name in ("normal", "fast"):
        parser.add_argument(f"--{name}-raw", type=Path, help="Relocated paired pipeline logs")
    check(**vars(parser.parse_args()))
