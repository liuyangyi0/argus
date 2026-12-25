"""Compare two local candidate reviews on identical source clips and windows."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

_STATUS = {"miss": "未匹配", "partial": "部分匹配", "hit": "匹配", "unknown": "待核"}
_TITLES = {"fast": "快速目标", "static": "静态物品", "normal": "正常片"}


def _index(items):
    result = {}
    for item in items:
        key = item["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in result:
            raise ValueError(f"无效或重复的编号 {key}")
        result[key] = item
    return result


def _read(folder):
    data = json.loads((folder / "review.json").read_text(encoding="utf-8"))
    clips = _index(data["clips"])
    if data["mode"] != "candidate" or clips.keys() != _TITLES.keys():
        raise ValueError(f"{folder} 需要快速、静态、正常三段完整的 candidate 报告")
    for key, clip in clips.items():
        if clip["mode"] != "candidate" or not re.fullmatch("[a-f0-9]{64}", clip["source_sha256"]):
            raise ValueError(f"{key} 模式或源片 SHA-256 无效")
        if (
            type(clip["frames"]) is not int
            or clip["frames"] < 1
            or not (math.isfinite(clip["fps"]) and clip["fps"] > 0)
        ):
            raise ValueError(f"{key} 帧数或帧率无效")
        cases = clip["cases"] = _index(clip["cases"])
        for name, case in cases.items():
            bounds = [case[k] * clip["fps"] for k in ("start", "end")]
            if not all(math.isclose(v, round(v), rel_tol=0, abs_tol=1e-6) for v in bounds):
                raise ValueError(f"{name} 窗口未对齐源帧")
            start, end = case["window"] = tuple(map(round, bounds))
            if not (
                0 <= start < end <= clip["frames"] and case["start"] <= case["at"] < case["end"]
            ):
                raise ValueError(f"{name} 时间超出源片或窗口")
            if key != "normal" and case["status"] not in _STATUS:
                raise ValueError(f"{name} 案例状态无效")
        if key != "normal" and not cases:
            raise ValueError(f"{key} 缺少正样本窗口")
        for counts in clip["counts"].values():
            if any(type(v) is not int or v < 0 for v in counts.values()):
                raise ValueError(f"{key} 计数无效")
    fast = clips["fast"]
    counts = fast["counts"]["fast"]
    if counts["passes"] != len(fast["cases"]) or counts["path_hits"] != sum(
        c["status"] == "hit" for c in fast["cases"].values()
    ):
        raise ValueError("快速经过的计数和案例不一致")
    return clips


def _require_same(key, a, b):
    for field in ("clip_id", "source_sha256", "frames", "fps"):
        if a[field] != b[field]:
            raise ValueError(f"{key} 的 {field} 不一致")
    for field in ("annotation_sha256", "glass_roi_xyxy"):
        if a.get(field) != b.get(field):
            raise ValueError(f"{key} 的 {field} 不一致")
    if key != "normal":
        windows = [{i: c["window"] for i, c in clip["cases"].items()} for clip in (a, b)]
        if windows[0] != windows[1]:
            raise ValueError(f"{key} 案例编号或源帧窗口不一致")


def _metrics(clip):
    """Yield label, count, denominator and the preferred direction of change."""
    counts = clip["counts"]
    if clip["id"] == "fast":
        f = counts["fast"]
        yield "轨迹匹配次数", f["path_hits"], f["passes"], 1
        yield "较高可信度经过匹配", f["high_hits"], f["high"], 1
        yield "有匹配的事件组", f["window_hits"], f["windows"], 1
    elif clip["id"] == "static":
        s = counts["static"]
        yield "补框前位置匹配采样", s["kept_hits"], s["window_samples"], 1
        yield "含离线补框的位置匹配采样", s["combined_hits"], s["window_samples"], 1
        yield "至少匹配过一次的物品", s["combined_windows"], len(clip["cases"]), 1
    else:
        f, s = counts["fast"], counts["static"]
        yield "快速轨迹候选帧", f["path_frames"], clip["frames"] - f["excluded"], -1
        yield "静态原始候选采样", s["raw"], s["samples"], -1
        yield "反光筛选后、弱边界分流前", s.get("after_background", s["kept"]), s["samples"], -1
        yield "静态保留采样", s["kept"], s["samples"], -1
        yield "弱边界待核采样", s.get("weak_samples"), s["samples"], 0
        yield "离线补框采样", s["extra"], s["samples"], 0
        yield "静态保留及补框采样并集", s["combined"], s["samples"], -1
        if "glass_roi_xyxy" in clip:
            yield "右侧玻璃区保留采样", s["glass_samples"], s["samples"], -1


def _clock(seconds):
    ms = round(seconds * 1000)
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def compare(before: Path, after: Path) -> list[str]:
    old, new = _read(before), _read(after)
    regressions, focus = [], []
    rows = ["| 录像 | 指标 | 改动前 | 改动后 | 数量变化 |", "|---|---|---:|---:|---:|"]
    for key, title in _TITLES.items():
        a, b = old[key], new[key]
        _require_same(key, a, b)
        for previous, current in zip(_metrics(a), _metrics(b), strict=True):
            label, x, total, direction = previous
            _, y, denominator, _ = current
            if total != denominator or any(v is not None and v > total for v in (x, y)):
                raise ValueError(f"{title} {label} 分母变化或计数越界")
            left, right = [f"{v:,} / {total:,}" if v is not None else "未分流" for v in (x, y)]
            diff = "—" if x is None or y is None else ("0" if y == x else f"{y - x:+,}")
            rows.append(f"| {title} | {label} | {left} | {right} | {diff} |")
            if direction and (y - x) * direction < 0:
                regressions.append(f"{title}的{label}从 {x:,} 变为 {y:,}")
        if key == "normal":
            # A different sample of suspects is expected on every run.
            for prefix, label in (("N-F", "快速轨迹"), ("N-S", "静态残留")):
                pool = [c for i, c in b["cases"].items() if i.startswith(prefix)]
                if pool:
                    case = max(pool, key=lambda c: c["end"] - c["start"])
                    focus.append(f"- 正常片 {_clock(case['at'])}　{case['id']} · {label}待核")
            continue
        for name, case in sorted(a["cases"].items(), key=lambda pair: pair[1]["start"]):
            x, y = case["status"], b["cases"][name]["status"]
            if x == y == "hit":
                continue
            change = f"{_STATUS[x]} → {_STATUS[y]}"
            focus.append(f"- {title} {_clock(case['at'])}　{name} · {change}")
            if (x == "hit" and y != "hit") or (x == "partial" and y in ("miss", "unknown")):
                regressions.append(f"{name} {change}")
    checks = [f"- {issue}" for issue in regressions] or ["本次检查未发现指标退步。"]
    lines = [
        "# 录像候选前后对照",
        "",
        "已核对报告记录的原片 SHA-256、源帧数、帧率和正样本窗口。[打开本次回放](index.html)",
        "",
        *rows,
        "",
        "表中变化按次数或采样数计算。弱边界单列待核，同一采样可能出现多个框，各行不能相加。"
        "粗框匹配和正常片候选只用于离线复核，无法推算最终告警召回率、每小时误报或延迟。",
        "",
        "## 退步检查",
        "",
        *checks,
        "",
        "## 重点时间码",
        "",
        "正样本沿用改动前的复核时刻，便于在两版录像中对照。正常片列出本次各类最长的待核样例。",
        "",
        *(focus or ["未发现需单独定位的案例。"]),
        "",
    ]
    (after / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    return regressions


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--fail-on-regression", action="store_true", help="出现指标退步时返回 1")
    args = parser.parse_args(argv)
    try:
        regressions = compare(args.before, args.after)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError) as exc:
        parser.error(f"无法对照两份报告，{exc}")
    print(f"{args.after / 'comparison.md'}  ·  退步项 {len(regressions)}")
    return int(args.fail_on_regression and bool(regressions))


if __name__ == "__main__":
    raise SystemExit(main())
