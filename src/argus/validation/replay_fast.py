"""Re-run the causal trajectory check on the full archived motion stream."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from argus.prefilter.trajectory_shadow import TrajectoryShadow
from argus.validation.spatial_review import _box, _iou


def _passes(archive: Path, frames: int):
    segments, index, truth = [], {}, {}
    rows = json.loads((archive / "fast-reference.json").read_text(encoding="utf8"))
    for number, row in enumerate(rows, 1):
        if row["id"] != number:
            raise ValueError("Unordered projectile windows")
        for j, item in enumerate(row["passes"], 1):
            start, end = item["start_frame"], item["end_frame"]
            if not 0 <= start <= end < frames or start in index:
                raise ValueError("Invalid projectile pass")
            segment = dict(
                id=f"F{number:02}-{j}",
                window=number,
                start=start,
                end=end,
                high=item["confidence"] == "high",
                raw=[],
                hits=[],
                blocked=0,
                kinds=Counter(),
                visible=[],
                observations=0,
            )
            for i in range(start, end + 1):
                if i in index:
                    raise ValueError("Overlapping projectile passes")
                index[i] = segment
                if str(i) in row["boxes_by_frame"]:
                    box = _box(row["boxes_by_frame"][str(i)])
                    if not box:
                        raise ValueError(f"Bad reference box at frame {i}")
                    truth[i] = box
                    segment["visible"].append(i)
            if not segment["visible"] or len(segment["visible"]) != item["boxed_frames"]:
                raise ValueError("Incomplete projectile labels")
            segments.append(segment)
    if not segments or sum(len(r["boxes_by_frame"]) for r in rows) != len(truth):
        raise ValueError("Missing pass or orphan projectile labels")
    return segments, index, truth


def _case(s, fps, caption):
    high = "较高" if s["high"] else "中等"
    start, end = s["start"], s["end"] + 1
    length = end - start
    if s["hits"]:
        at = s["hits"][0]
        label = "轨迹匹配"
        kinds = {
            "adjacent": "相邻两点",
            "triple_gap": "跨帧三点",
            "triple_single": "孤立三点",
            "local_triple": "局部差分三点",
            "local_pair": "局部差分两点",
        }
        reason = "命中依据为" + "、".join(kinds[k] for k in s["kinds"]) + "。"
        status = "hit"
    else:
        at = s["visible"][len(s["visible"]) // 2]
        status = "miss"
        label = "轨迹未匹配"
        reason = "未形成各点都对上物品粗框的轨迹。"
        if s["blocked"] == length:
            reason = "该片段的原始快速分支均被全局运动判断拦下。"
            label = "全局运动拦截"
    raw = "命中" if s["raw"] else "未命中"
    note = (
        f"粗标可信度{high}，{length} 帧中有 {len(s['visible'])} 帧标了位置。原候选{raw}。"
        f"原分支有 {s['blocked']} 帧受全局运动抑制，{s['observations']} 帧有可用观测。{reason}"
    )
    caption(start, end, f"{s['id']}   /   {label}   /   原候选{raw}")
    return dict(
        id=s["id"],
        title=f"第 {s['window']:02} 组 · 第 {s['id'].split('-')[1]} 次经过",
        status=status,
        start=start / fps,
        end=end / fps,
        at=at / fps,
        note=note,
    )


def _normal_cases(points, fps):
    # Group only for navigation. This is not the product's incident cooldown.
    groups = []
    for i, box in points:
        if not groups or i - groups[-1][-1][0] > fps:
            groups.append([])
        groups[-1].append((i, box))
    cases = []
    for j, group in enumerate(groups, 1):
        i, box = group[0]
        x, y = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        cases.append(
            dict(
                id=f"N-F{j:02}",
                title=f"快速候选 · 第 {j} 段",
                status="suspect",
                start=i / fps,
                at=i / fps,
                end=(group[-1][0] + 1) / fps,
                note=f"正常片有 {len(group)} 帧出现轨迹，首框中心 ({x}, {y})。间隔不超过 1 秒的帧合并展示。",
            )
        )
    return cases


def _clear_of_border(boxes):
    """A new local path must include one observation clear of image truncation.

    Allow a projectile to enter from any edge, but not a partial limb or head
    that stays against the border throughout this short track.
    """
    return any(
        min(x, 1920 - right) >= 0.1 * (right - x) and min(y, 1080 - bottom) >= 0.1 * (bottom - y)
        for x, y, right, bottom in boxes
    )


def add_fast(
    archive: Path,
    *,
    normal: bool,
    frames: int,
    fps: float,
    add_box,
    add_caption,
    improved: bool = False,
):
    segments, index, truth = ([], {}, {}) if normal else _passes(archive, frames)
    actor = TrajectoryShadow()
    counts = Counter(raw_frames=0, path_frames=0)
    matched, points = set(), []
    unlabeled = []
    key = "negfast" if normal else "fast"
    recovery = {}
    if improved:
        from argus.validation.fast_recovery import load_recovery

        paths = load_recovery(archive, key, frames, fps)
        recovery = {i: p for i, p in paths.items() if _clear_of_border(p["boxes"])}
        counts["border_only_frames"] = len(paths) - len(recovery)
        counts["local_frames"] = len(recovery)
    path = archive / f"{key}.jsonl"
    with path.open(encoding="utf8") as f:
        for i, line in zip(range(frames), f, strict=True):
            row = json.loads(line)
            if row["i"] != i or row["state"] not in {
                "excluded",
                "compared",
                "start_or_gap",
                "global_motion",
            }:
                raise ValueError(f"Bad motion record at frame {i}")
            counts[row["state"]] += 1
            segment = index.get(i)
            if row["state"] in ("excluded", "global_motion"):
                actor.reset()
                if segment:
                    if row["state"] == "excluded":
                        raise ValueError("A projectile pass overlaps the warm-up")
                    segment["blocked"] += 1
                if row["state"] == "excluded":
                    continue
                proposals = []
            else:
                if row["state"] == "start_or_gap":
                    actor.reset()
                if segment and row["p"]:
                    segment["observations"] += 1
                selected = [p["bbox"] for p in row["p"] if p["selected"]]
                counts["raw_frames"] += bool(selected)
                for b in selected:
                    add_box(i, i + 1, b, "raw")
                    if i in truth and _iou(b, truth[i]) >= 0.30:
                        segment["raw"].append(i)
                review = actor.observe(row["p"], frame_id=i, timestamp=i / fps)
                if review["state"] == "invalid_input":
                    raise ValueError(f"Unusable motion input at frame {i}")
                proposals = review["proposals"]
            if i in recovery:
                counts["added_path_frames"] += not proposals
                if not segment and not normal and not proposals:
                    counts["added_outside_passes"] += 1
                    unlabeled.append(i)
                proposals.append(recovery[i])
            counts["path_frames"] += bool(proposals)
            if proposals and normal:
                points.append((i, proposals[0]["bbox"]))
                add_caption(i, i + 1, "正常片   /   出现快速轨迹候选")
            drawn = set()
            for p in proposals:
                counts[p["kind"]] += 1
                # Only draw the current observation. Never backfill earlier detections.
                if tuple(p["bbox"]) not in drawn:
                    add_box(i, i + 1, p["bbox"], "kept")
                    drawn.add(tuple(p["bbox"]))
                ids = p["frame_ids"]
                if segment and all(
                    t in truth and index[t] is segment and _iou(truth[t], b) >= 0.30
                    for t, b in zip(ids, p["boxes"], strict=True)
                ):
                    segment["hits"].append(i)
                    segment["kinds"][p["kind"]] += 1
                    matched.update(ids)
    if normal:
        cases = _normal_cases(points, fps)
        metrics = [
            {"label": "快速原候选帧", "value": str(counts["raw_frames"])},
            {"label": "快速复核轨迹帧", "value": str(counts["path_frames"])},
        ]
    else:
        for i, box in truth.items():
            add_box(i, i + 1, box, "match" if i in matched else "miss")
        # Prioritize high-confidence misses while preserving capture order within each group.
        cases = [_case(s, fps, add_caption) for s in segments]
        high_ids = {s["id"] for s in segments if s["high"]}
        cases.sort(key=lambda c: (c["status"] != "miss", c["id"] not in high_ids))
        hits = [s for s in segments if s["hits"]]
        counts.update(
            windows=len({s["window"] for s in segments}),
            passes=len(segments),
            raw_hits=sum(bool(s["raw"]) for s in segments),
            path_hits=len(hits),
            high=sum(s["high"] for s in segments),
            high_hits=sum(s["high"] for s in hits),
            window_hits=len({s["window"] for s in hits}),
            labeled_frames=len(truth),
        )
        metrics = [
            {"label": "原候选命中次数", "value": f"{counts['raw_hits']} / {len(segments)}"},
            {"label": "轨迹匹配次数", "value": f"{len(hits)} / {len(segments)}"},
            {"label": "较高可信度经过", "value": f"{counts['high_hits']} / {counts['high']}"},
            {
                "label": "至少匹配一次的事件组",
                "value": f"{counts['window_hits']} / {counts['windows']}",
            },
        ]
    result = dict(cases=cases, counts=dict(counts), metrics=metrics)
    if unlabeled:
        result["unlabeled_cases"] = [
            dict(
                id=f"U{i}",
                title=f"标注范围外 · F {i}",
                status="unknown",
                start=i / fps,
                end=(i + 1) / fps,
                at=i / fps,
                note="局部差分新增轨迹。这里没有物品位置标注，单独复核，不计入命中或误报。",
            )
            for i in unlabeled
        ]
    return result
