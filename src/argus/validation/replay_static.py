"""Reconstruct static candidate overlays from the archived 30 fps probe streams."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from argus.validation.replay_alerts import _source_boxes
from argus.validation.replay_video import sha256
from argus.validation.spatial_review import _box, _iou, _project_box

_STEP = 6
_START = 3600  # The second reference is taken during the first two minutes.
_NAMES = (
    "纸卡",
    "花贴",
    "粉色小袋",
    "长黑条",
    "小黑条",
    "深色包装",
    "白线端头",
    "吊牌",
    "黄色标签",
    "小黑块",
)


def _samples(root: Path, key: str, frames: int):
    """Join by frame, track and box. Missing review data must never count as a rejection."""
    with (
        (root / "alignment" / f"{key}.jsonl").open(encoding="utf-8") as aligned,
        (root / "reflection" / f"{key}.review").open(encoding="utf-8") as reviews,
        (root / "small-objects" / f"{key}.v3.jsonl").open(encoding="utf-8") as proposals,
    ):
        for i, line in zip(range(0, frames, _STEP), aligned, strict=True):
            row = json.loads(line)
            if row["i"] != i:
                raise ValueError(f"{key} alignment mismatch at frame {i}")
            if i < 900:  # Reflection scores begin at 30s, proposals at 120s.
                continue
            observed = []
            for p in row["p"]:
                if not p["observed"]:
                    continue
                review = json.loads(next(reviews, "{}"))
                if (review.get("i"), review.get("t"), review.get("b")) != (
                    i,
                    p["track_id"],
                    p["bbox"],
                ):
                    raise ValueError(f"{key} reflection mismatch at frame {i}")
                observed.append(review)
            if i < _START:
                continue
            extra = json.loads(next(proposals, "{}"))
            if extra.get("i") != i:
                raise ValueError(f"{key} proposal mismatch at frame {i}")
            yield i, row, observed, extra["proposals"]
        if reviews.readline() or proposals.readline():
            raise ValueError(f"{key} has trailing candidate records")


def _improved_samples(root: Path, key: str, frames: int):
    """Join the second pass to the original stream without creating observations in gaps."""
    binding = json.loads((root / f"alignment/{key}.done.json").read_text(encoding="utf8"))
    digest = binding["baseline"]["source_sha256_prechecked"]

    def source(name):
        path = root / f"improvement/{name}/{key}.jsonl"
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf8"))
        if (
            meta["version"] != 1
            or meta["source_sha256"] != digest
            or sha256(path) != meta["output_sha256"]
        ):
            raise ValueError(f"{name} evidence mismatch for {key}")
        return path, meta

    reflections, reflection_meta = source("reflection")
    recovery, meta = source("static")
    recovered = {}
    with recovery.open(encoding="utf8") as stream:
        for line in stream:
            item = json.loads(line)
            i = item["i"]
            if i in recovered or not _START <= i < frames or i % _STEP:
                raise ValueError(f"Invalid recovered frame {i}")
            for p in item["proposals"]:
                if (
                    p["kind"] not in ("extent_recovered", "compact_recovered")
                    or p["support_pixels"] <= 0
                    or not _box(p["bbox"])
                ):
                    raise ValueError(f"Bad recovery observation at {i}")
            recovered[i] = item["proposals"]
    if (
        meta["frames"] != frames
        or meta["rows"] != len(recovered)
        or meta["proposals"] != sum(map(len, recovered.values()))
    ):
        raise ValueError(f"Incomplete static recovery for {key}")
    seen = samples = 0
    with reflections.open(encoding="utf8") as stream:
        for i, row, observed, extra in _samples(root, key, frames):
            samples += 1
            for p in observed:
                result = json.loads(next(stream, "{}"))
                if any(result.get(k) != p[k] for k in ("i", "t", "b")):
                    raise ValueError(f"Reflection review out of sync at {i}")
                seen += 1
                p["matches_background"] = result["matches_background"]
                p["weak"] = result["review_state"] == "weak_boundary"
            for proposal in recovered.pop(i, ()):
                if row["state"] == "global_change" or row["scene"] not in ("stable", "alignable"):
                    raise ValueError(f"Recovered observation across a scene break at {i}")
                if proposal["kind"] == "extent_recovered":
                    # An extent refinement cannot resurrect a rejected reflection.
                    if not any(
                        p["b"] == proposal["source_bbox"]
                        and p["normal"]
                        and not p["matches_background"]
                        and not p["weak"]
                        for p in observed
                    ):
                        continue
                extra.append(proposal)
            yield i, row, observed, extra
        if stream.readline() or seen != reflection_meta["rows"] or samples != meta["samples"]:
            raise ValueError(f"Incomplete reflection or recovery evidence for {key}")


def _events(root: Path, frames: int) -> list[dict]:
    # Read reference windows only. Recompute all outcomes from the individual samples.
    path = root / "small-objects/static.v3.summary.json"
    events = []
    end = _START - 1
    for item in json.loads(path.read_text(encoding="utf-8"))["events"]:
        box = _box(item["bbox"])
        start, mid = item["start"], item["frame"] // _STEP * _STEP
        if box is None or not end < start <= mid <= item["end"] < frames:
            raise ValueError("Invalid static reference window")
        end = item["end"]
        number = item["id"]
        name = _NAMES[number - 1] if 1 <= number <= len(_NAMES) else "物品"
        events.append(
            dict(
                id=f"S{number:02d}",
                title=f"{number:02d} {name}",
                start=start,
                end=end,
                mid=mid,
                box=box,
                samples=0,
                raw=0,
                kept=0,
                hits=0,
                middle=None,
                gaps=[],
            )
        )
    if not events:
        raise ValueError("Missing static reference windows")
    return events


def _normal_cases(runs: list, fps: float, width: int, height: int, frames: int) -> list[dict]:
    # Show long uninterrupted runs in different parts of the cabinet and at different times.
    cases, seen = [], set()
    for start, last, box in sorted(runs, key=lambda r: r[0] - r[1]):
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        cell = int(8 * x / width), int(5 * y / height)
        if cell in seen or any(abs(start / fps - c["start"]) < 5 for c in cases):
            continue
        seen.add(cell)
        n = (last - start) // _STEP + 1
        cases.append(
            dict(
                id=f"N-S{len(cases) + 1:02d}",
                title=f"静态残留 · 连续 {n * _STEP / fps:g} 秒",
                status="suspect",
                start=start / fps,
                end=min(frames, last + _STEP) / fps,
                at=(start + last) / (2 * fps),
                note=f"同一轨迹连续保留 {n} 次，起点中心约 ({x:.0f}, {y:.0f})。"
                "请核对反光或真实变化。",
            )
        )
        if len(cases) == 6:
            break
    return cases


def _event_case(e: dict, fps: float, frames: int) -> dict:
    middle = e["middle"]
    if not e["samples"] or middle is None:
        status = "unknown"
    elif not e["hits"]:
        status = "miss"
    elif middle < 0.30 or e["gaps"]:
        status = "partial"
    else:
        status = "hit"
    note = (
        f"反光筛选后位置匹配 {e['kept']}/{e['samples']} 次，"
        f"加离线补框后 {e['hits']}/{e['samples']} 次。"
    )
    if middle is not None:
        note += f"中点 IoU {middle:.6f}。"
    at = e["mid"]
    if e["gaps"]:
        n, first = max(e["gaps"])
        note += f"中途最长断开 {n} 次采样，共 {n * _STEP / fps:g} 秒。"
        if middle is not None and middle >= 0.30:
            at = first + n // 2 * _STEP
    return dict(
        id=e["id"],
        title=e["title"],
        status=status,
        start=e["start"] / fps,
        end=min(frames, (e["end"] // _STEP + 1) * _STEP) / fps,
        at=at / fps,
        note=note,
    )


def add_static(
    archive: Path,
    *,
    normal: bool,
    frames: int,
    fps: float,
    width: int,
    height: int,
    add_box: Callable,
    add_caption: Callable,
    glass_roi: tuple[int, int, int, int] | None = None,
    improved: bool = False,
) -> dict:
    """Report sample counts, never alarm counts. Windows use inclusive source indices."""
    if fps != 30 or frames <= _START:
        raise ValueError("Static archives require 30 fps and more than 120 seconds")
    key = "negstatic" if normal else "static"
    events = [] if normal else _events(archive, frames)
    counts = Counter(
        samples=0,
        excluded=0,
        raw=0,
        structured=0,
        kept=0,
        extra=0,
        combined=0,
        window_samples=0,
        raw_hits=0,
        kept_hits=0,
        combined_hits=0,
    )
    runs, tracks = [], {}
    samples = _improved_samples if improved else _samples
    for i, row, observed, extra in samples(archive, key, frames):
        if row["scene"] not in ("stable", "alignable"):
            counts["excluded"] += 1
            continue
        matrix = row["H"]
        if row["scene"] == "alignable" and matrix is None:
            raise ValueError(f"Missing static registration at frame {i}")
        guard = dict(geometry_normalization_applied=matrix is not None, homography=matrix)
        objects = [{"bbox": p["b"]} for p in observed] + extra
        boxes, state = _source_boxes(objects, {"scene_guard": guard}, width, height)
        if objects and state != "verified":
            raise ValueError(f"Invalid static geometry at frame {i}")
        end = min(i + _STEP, frames)
        retained = []
        for p, box in zip(observed, boxes):
            add_box(i, end, box, "raw")
            if p["matches_background"]:
                add_box(i, end, box, "reflection")
                continue
            if not p["normal"] or p.get("weak"):
                continue
            add_box(i, end, box, "kept")
            retained.append(p["b"])
            if normal:
                track = p["t"]
                if track not in tracks or tracks[track][1] != i - _STEP:
                    tracks[track] = [i, i, box]
                    runs.append(tracks[track])
                tracks[track][1] = i
        for box in boxes[len(observed) :]:
            add_box(i, end, box, "kept")
        counts["samples"] += 1
        counts["raw"] += bool(observed)
        counts["structured"] += any(p["normal"] for p in observed)
        if improved:
            counts["after_background"] += any(
                p["normal"] and not p["matches_background"] for p in observed
            )
            counts["weak_samples"] += any(p["normal"] and p["weak"] for p in observed)
            counts["recovered"] += any(p["kind"].endswith("_recovered") for p in extra)
        counts["kept"] += bool(retained)
        if glass_roi is not None:
            left, top, right, bottom = glass_roi
            counts["glass_samples"] += any(
                left <= (x1 + x2) / 2 < right and top <= (y1 + y2) / 2 < bottom
                for x1, y1, x2, y2 in retained
            )
            if improved:
                counts["glass_after_background"] += any(
                    left <= (p["b"][0] + p["b"][2]) / 2 < right
                    and top <= (p["b"][1] + p["b"][3]) / 2 < bottom
                    for p in observed
                    if p["normal"] and not p["matches_background"]
                )
        counts["extra"] += bool(extra)
        counts["combined"] += bool(retained or extra)
        event = next((e for e in events if e["start"] <= i <= e["end"]), None)
        if event is None:
            continue
        # Match in detector coordinates without rounding or inverse-warp enlargement.
        target = event["box"] if matrix is None else _project_box(event["box"], matrix)
        if target is None:
            raise ValueError(f"Invalid reference projection at frame {i}")
        raw = any(_iou(target, p["b"]) >= 0.30 for p in observed)
        kept = max((_iou(target, b) for b in retained), default=0.0)
        score = max(kept, max((_iou(target, p["bbox"]) for p in extra), default=0.0))
        hit = score >= 0.30
        event["samples"] += 1
        event["raw"] += raw
        event["kept"] += kept >= 0.30
        event["hits"] += hit
        if hit:
            previous = event.get("last")
            if previous is not None and i > previous + _STEP:
                event["gaps"].append(((i - previous) // _STEP - 1, previous + _STEP))
            event["last"] = i
        if i == event["mid"]:
            event["middle"] = score
        add_box(i, end, event["box"], "match" if hit else "miss")
        label = "离线补框匹配" if hit and kept < 0.30 else "位置匹配" if hit else "位置未匹配"
        add_caption(i, end, f"{event['title']} · {label}")

    if normal:
        cases = _normal_cases(runs, fps, width, height, frames)
        metrics = [
            {
                "label": "静态采样 · 原始 → 结构筛选 → 反光筛选",
                "value": f"{counts['raw']} → {counts['structured']} → {counts['kept']}",
            },
            {"label": "静态可用采样 · 预热两分钟后", "value": str(counts["samples"])},
            {"label": "离线小物品补框采样", "value": str(counts["extra"])},
        ]
        if improved:
            metrics[0] = {
                "label": "结构筛选 → 反光筛选 → 强候选",
                "value": f"{counts['structured']} → {counts['after_background']} → {counts['kept']}",
            }
            metrics[2] = {"label": "含弱边界待核", "value": str(counts["weak_samples"])}
        if glass_roi is not None:
            metrics.append(
                {"label": "右侧玻璃区有保留框的采样", "value": str(counts["glass_samples"])}
            )
    else:
        for name, field in (
            ("window_samples", "samples"),
            ("raw_hits", "raw"),
            ("kept_hits", "kept"),
            ("combined_hits", "hits"),
        ):
            counts[name] = sum(e[field] for e in events)
        cases = [_event_case(e, fps, frames) for e in events]
        counts["kept_windows"] = sum(bool(e["kept"]) for e in events)
        counts["combined_windows"] = sum(bool(e["hits"]) for e in events)
        metrics = [
            {
                "label": "匹配过的物品 · 加离线补框前后",
                "value": f"{counts['kept_windows']} → {counts['combined_windows']} / {len(events)}",
            },
            {
                "label": "位置匹配采样 · 加离线补框前后",
                "value": f"{counts['kept_hits']} → {counts['combined_hits']}",
            },
            {"label": "粗框窗口采样", "value": str(counts["window_samples"])},
            {
                "label": "中点位置匹配 · 含离线补框",
                "value": f"{sum((e['middle'] or 0) >= 0.30 for e in events)} / {len(events)}",
            },
        ]
    return dict(metrics=metrics, cases=cases, counts=dict(counts))
