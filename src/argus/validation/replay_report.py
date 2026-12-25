"""Local review index and case list. No server, network or production side effects."""

from __future__ import annotations

import csv
import json
from importlib.resources import files
from pathlib import Path

from argus.validation.replay_video import highlights


def _clock(seconds):
    count = round(seconds * 1000)
    return f"{count // 60000:02d}:{count // 1000 % 60:02d}.{count % 1000:03d}"


def _safe(value):
    # Prevent annotation titles from being interpreted as formulas when opening a CSV.
    raw = str(value)
    return "'" + raw if raw.lstrip().startswith(("=", "+", "@", "-")) else raw


def _cell(text):
    return " ".join(str(text).split()).replace("|", r"\|").replace("<", "&lt;")


def write_review(root: Path, clips: list[dict], *, make_highlights: bool) -> None:
    (mode,) = {c["mode"] for c in clips}
    candidates = mode == "candidate"
    labels = {
        "hit": "候选命中" if candidates else "告警命中",
        "miss": "轨迹未匹配" if candidates else "告警漏报",
        "partial": "部分匹配",
        "suspect": "疑似误报",
        "unknown": "待核实",
    }
    if candidates:
        note = (
            "原片与历史候选记录已按来源校验。快速轨迹逐帧复算，静态框每 6 帧更新，"
            "含离线小物品补框。粗框用于复核，无法据此计算最终告警召回率、每小时误报数或延迟。"
        )
    else:
        note = (
            "读取完整流水线回放。蓝框只展示有可靠坐标的最终告警。"
            "案例供定位，正式事件指标及模型身份以原回归报告为准。"
        )
    improved = all(c.get("improved") for c in clips)
    if improved:
        note = (
            "同批录像离线复测，含局部运动轨迹和静态补框。蓝框为保留候选，紫框为反光相容。"
            "弱边界仍留橙框，低对比物品需核实。未运行 GPU 最终告警。"
        )
    title = "第一阶段录像复测 · 改进版" if improved else "第一阶段录像复核"
    review = dict(title=title, note=note, mode=mode, clips=clips)
    lines = [f"# {title}", "", note, "", "[打开本地播放器](index.html)", ""]
    if candidates and make_highlights:
        entries = highlights(root, clips)
        if entries:
            review.update(highlight="highlights.mp4", chapters=entries)
            lines.extend(
                ["[问题片段速览](highlights.mp4) · 快速片段放慢至 0.25 倍，底栏显示原片时间。", ""]
            )
            lines.extend([f"- {_clock(item['at'])}　{item['case']}" for item in entries] + [""])
    if candidates:
        for clip in clips:
            if "glass_roi_xyxy" not in clip:
                continue
            counts = clip["counts"]["static"]
            filtered = counts.get("after_background", counts["kept"])
            lost = counts["structured"] - filtered
            triage = ""
            if improved:
                triage = (
                    f"其中 {counts['glass_after_background']:,} 个在右侧玻璃区域。"
                    f"另有 {filtered - counts['kept']:,} 个采样仅剩弱边界，保留待核。"
                    f"有较强候选的采样共 {counts['kept']:,} 个。"
                )
            ratio = counts["glass_samples"] / counts["kept"] if counts["kept"] else 0
            lines.extend(
                [
                    "## 正常片还有哪些干扰",
                    "",
                    f"在 {counts['samples']:,} 个可用静态采样中，原始候选占 {counts['raw']:,} 个，"
                    f"结构筛选后有 {counts['structured']:,} 个，反光规则又去掉 {lost:,} 个，"
                    f"剩余 {filtered:,} 个。{triage}"
                    f"其中 {counts['glass_samples']:,} 个（{ratio:.1%}）有框中心落在右侧玻璃区域。"
                    f"该区域取配准参考图中的 {clip['glass_roi_xyxy']}，仅用于统计。"
                    "同一采样可以有多个框，落在玻璃区域也可能对应真实物品。",
                    "",
                ]
            )
        lines.extend(
            [
                "## 如何判读",
                "",
                "- 橙色为原始候选，紫色为与背景反光相容的候选，蓝色为复核保留或离线补充。"
                "绿色和红色是已匹配和未匹配的物品粗框。为便于区分，橙框和粗框在显示时略向外扩。",
                "- 快速片前 30 秒不评分。每条轨迹的所有观测必须在同一次经过内与同帧粗框的交并比"
                "均达到 0.30。绿色只说明该帧属于匹配轨迹，蓝框在轨迹形成时才显示。"
                "原候选按一帧匹配计算，两种命中口径不同。",
                "- 静态分支前 120 秒用于预热，之后每 0.2 秒取样，跳过不能对齐的场景。"
                "按定位交并比 0.30 复核。命中过一次并不保证整个时段都跟得住。",
                "- 正常片的静态案例只选不同位置的长轨迹，快速案例按间隔不超过 1 秒分组。"
                "数量只用于导航。正片中没有粗框的位置不会被自动当成负样本。",
                "",
            ]
        )
    with (root / "events.csv").open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "模式",
                "视频",
                "案例",
                "状态",
                "开始秒",
                "结束秒(不含)",
                "定位秒",
                "原片帧号(从0开始)",
                "目标",
                "说明",
            ]
        )
        for clip in clips:
            name = clip["id"]
            lines.extend(
                [
                    f"## [{clip['title']}]({clip['video']})",
                    "",
                    f"{clip['frames']:,} 帧 · {clip['fps']:g} fps · {_clock(clip['duration'])}",
                    "",
                ]
            )
            lines.extend([f"- {m['label']}　{m['value']}" for m in clip["metrics"]] + [""])
            if clip.get("unlabeled_cases"):
                lines.extend([f"额外待核的 {len(clip['unlabeled_cases'])} 帧不计入经过次数。", ""])
            lines.extend(["| 定位 | 案例 | 判断 | 说明 |", "| --- | --- | --- | --- |"])
            for case in clip["cases"] + clip.get("unlabeled_cases", []):
                key = case["id"]
                at = case["at"]
                status = labels[case["status"]]
                link = f"index.html#{name}/{key}"
                lines.append(
                    f"| [{_clock(at)}]({link}) | {key} {_cell(case['title'])} "
                    f"| {status} | {_cell(case['note'])} |"
                )
                writer.writerow(
                    [
                        mode,
                        clip["video"],
                        key,
                        status,
                        round(case["start"], 6),
                        round(case["end"], 6),
                        round(at, 6),
                        round(at * clip["fps"]),
                        _safe(case["title"]),
                        _safe(case["note"]),
                    ]
                )
            lines.append("")
    (root / "report.md").write_text("\n".join(lines), encoding="utf8")
    data = json.dumps(review, ensure_ascii=False, allow_nan=False, indent=2)
    (root / "review.json").write_text(data, encoding="utf8")
    template = files("argus.validation").joinpath("replay_player.html").read_text(encoding="utf8")
    html = template.replace("__REPLAY_JSON__", data.replace("<", r"\u003c"))
    (root / "index.html").write_text(html, encoding="utf8")
