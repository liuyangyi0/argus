"""Recreate a self-contained side-by-side review from full-frame quality traces."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from html import escape
from pathlib import Path

import cv2

if __package__:
    from . import quality_static_score as score
else:
    import quality_static_score as score

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ROOT / ".local-validation/frozen-gpu-20261225/glass/static-groups.json"
VIDEO = ROOT / "data/regression/clips/positive/pos_static_foreign_10events_wide_20260613_103042.mp4"
NORMAL_FRAMES = 54_000
WIDTH, HEIGHT = 1920, 1080


def _snapshots(video, source, regions):
    """Read each frame once. Keep full representative frames and lossless alert crops."""
    with video.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != source:
            raise ValueError("source hash mismatch")
    cap = cv2.VideoCapture(str(video))
    try:
        if not (cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) == score.STATIC_FRAMES
                and abs(cap.get(cv2.CAP_PROP_FPS) - score.FPS) < 0.001):
            raise ValueError("unexpected video metadata")
        for i, (x, y, w, h) in regions.items():
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, i):
                raise ValueError(f"cannot seek to frame {i}")
            ok, frame = cap.read()
            if not (ok and frame.shape == (HEIGHT, WIDTH, 3)
                    and cap.get(cv2.CAP_PROP_POS_FRAMES) == i + 1):
                raise ValueError(f"missing or misplaced frame {i}")
            ok, png = cv2.imencode(".png", frame[y:y + h, x:x + w])
            if not ok:
                raise ValueError(f"cannot encode frame {i}")
            yield base64.b64encode(png).decode("ascii")
    finally:
        cap.release()


def _region(boxes):
    """Zoom around all supplied boxes, preserving original frame coordinates."""
    left = min(b[0] for b in boxes)
    top = min(b[1] for b in boxes)
    right = max(b[2] for b in boxes)
    bottom = max(b[3] for b in boxes)
    unit = math.ceil(max(44, (right - left) * 0.4, (bottom - top) * 0.5))
    w, h = min(WIDTH, 4 * unit), min(HEIGHT, 3 * unit)
    x = min(WIDTH - w, max(0, round((left + right - w) / 2)))
    y = min(HEIGHT - h, max(0, round((top + bottom - h) / 2)))
    return x, y, w, h


def _window(boxes):
    return " ".join(map(str, _region(boxes)))


def _rect(box, kind):
    x, y, right, bottom = box
    return (f'<rect class="{kind}" x="{x}" y="{y}" width="{right-x}" '
            f'height="{bottom-y}" fill="none" vector-effect="non-scaling-stroke"/>')


def _alerts(event, samples):
    """Resolve the exact issuing track. Another box on this frame cannot substitute."""
    for kind, label in (("first", "窗内首报"), ("early", "同轨提前告警")):
        i = event[kind + "_alert"]
        if i is None:
            continue
        track = event[kind + "_track"]
        rows = [r for r in samples[i] if r["track"] == track and r["alert"]]
        if len(rows) != 1:
            raise ValueError(f"missing or ambiguous issuing track {track} at frame {i}")
        box = rows[0]["box"]
        iou = score._iou(event["target"], box)
        if iou != event[kind + "_iou"]:
            raise ValueError(f"alert box changed at frame {i}")
        yield label, i, track, box, iou


def _panel(name, e, rows, alerts):
    target = e["target"]
    matches = sorted(((score._iou(target, r["box"]), r["box"]) for r in rows), reverse=True)
    overlap = [(v, b) for v, b in matches if v > 0]
    best = (f'最佳单框 IoU {overlap[0][0]:.3f}' if overlap else '无相交候选框')
    boxes = "".join(_rect(b, "candidate") for _, b in overlap)
    notice = "未命中"
    if e["hit"]:
        notice = f'距窗起点 {e["delay_s"]:.2f} 秒'
    early = "无"
    if e["early_alert"] is not None:
        early = f'提前 {-e["early_delay_s"]:.2f} 秒'
    figures = []
    for label, i, track, box, iou in alerts:
        figures.append(f"""<figure><figcaption><b>{label} · 第 {i} 帧</b>
<small>轨迹 {track} · 参考 IoU {iou:.3f}</small></figcaption>
<svg viewBox="{_window([target, box])}" role="img" aria-label="{e['id']} {name}{label} 第 {i} 帧">
<use href="#img-{i}"/>{_rect(box, 'candidate')}{_rect(target, 'truth')}</svg></figure>""")
    coverage = (f"{e['issued_frames']} / {e['issued_possible']} 帧"
                if e.get("issued_possible") else "无匹配告警")
    return f"""<section><h3>{name}<small>{best}</small></h3>
<svg viewBox="{_window([target])}" role="img" aria-label="{e['id']} {name}代表帧">
<use href="#img-{e['representative']}"/>{boxes}{_rect(target, 'truth')}</svg>
<dl><dt>窗内定位</dt><dd>{e['matched_frames']} / {e['end'] - e['start'] + 1} 帧</dd>
<dt>窗内首报</dt><dd>{notice}</dd><dt>同轨提前告警</dt><dd>{early}</dd>
<dt>发报后同轨覆盖</dt><dd>{coverage}</dd></dl>
{''.join(figures)}</section>"""


def _summary(label, data, normal):
    extra = "未提供" if normal is None else f'{normal["alerts"]} 条，{normal["alerts_per_hour"]:g} 条/小时'
    return (f'<tr><th>{label}</th><td>{data["located"]}/{data["total"]}</td>'
            f'<td>{data["hits"]}/{data["total"]}</td>'
            f'<td>{data["glass_hits"]}/{data["glass_total"]}</td>'
            f'<td>{data["early"]} 件</td><td>{extra}</td></tr>')


_HEADER = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>静态物品定位与首报复核</title><style>
*{box-sizing:border-box}body{margin:32px auto;padding:0 18px;max-width:1050px;background:#f4f6f8;
color:#163243;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}h1,h2,h3,p,dl{margin:10px 0}
h1{font-size:1.65rem}h2{font-size:1.12rem}small,p,dl,summary{font-size:.88rem}
article,header{padding:18px 24px;margin:20px auto;background:white;border:1px solid #d7e1e8;
border-radius:14px;break-inside:avoid}a,summary{color:#005e75;cursor:pointer}
nav a{display:inline-block;margin:0 .95em .3em 0}figure{margin:12px 0 0}figcaption{font-size:.9rem;
margin-bottom:5px}h3,figcaption{display:flex;flex-wrap:wrap;align-items:baseline;
justify-content:space-between}small{font-weight:400;color:#446076}table{width:100%;
border-collapse:collapse;font-size:.9rem}td,th{border-bottom:1px solid #d7e1e8;text-align:left;
padding:.55rem .4rem}tr:first-child th{background:#eef4f7}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}
section svg,details svg{display:block;width:100%;height:auto;background:#142533}
.truth{stroke:#00ffd1;stroke-width:2;stroke-dasharray:7 4}.candidate{stroke:#ff941f;stroke-width:3}
dl{display:grid;grid-template-columns:auto 1fr;gap:4px 12px}dt{color:#4b6476}dd{margin:0}
@media(max-width:680px){body{margin:10px auto;padding:0 7px}header,article{padding:12px}
.grid{grid-template-columns:1fr;gap:6px}table{font-size:.75rem}td,th{padding:5px 2px}}
</style><body><header id="top"><h1>静态物品定位与首报复核</h1>
<p>灰度对照使用大面积亮度变化候选，实验分支加入色度和原分辨率小物品候选。两者使用相同的 GPU 特征。</p>
<p>上图为同一代表帧，橙色实线标出相交候选框。下图取自实际发报帧，只标出发报轨迹的检测框。
青色虚线沿用代表帧的人工粗标框，在其他帧中仅作位置参考。录像没有逐帧人工标注。</p>
<p>窗内首报按告警发生帧的单框 IoU ≥ 0.30 判定。同轨提前告警单列，可能与其他轨迹的窗内首报并存。
时间差相对标注窗起点计算。发报后同轨覆盖只看首个发报框也达到门槛的轨迹，
从发报帧和窗起点中较晚的一帧算到窗尾。正常片只统计静态分支。</p>
<table><tr><th>版本</th><th>窗内定位</th><th>窗内首报</th><th>玻璃窗内首报</th>
<th>提前告警</th><th>正常片误报</th></tr>"""


def render(video, groups, baseline, candidate, output, normal_baseline=None, normal_candidate=None):
    if (normal_baseline is None) != (normal_candidate is None):
        raise ValueError("need both normal traces or neither")
    if output.exists():
        raise FileExistsError(output)
    labels = json.loads(groups.read_bytes())
    versions = ("灰度对照", "实验分支")
    traces = (baseline, candidate)
    reports = [score.score_static(path, groups) for path in traces]
    normals = [score.score_normal(path, NORMAL_FRAMES) if path else None
               for path in (normal_baseline, normal_candidate)]
    events = [labels["events"][e["id"]] for e in reports[0]["events"]]
    frames = [e["representative"] for e in events]
    if not all(type(i) is int and e["start"] <= i <= e["end"]
               for i, e in zip(frames, events, strict=True)):
        raise ValueError("representative frame outside annotation window")
    samples, notices = [], []
    zooms = {}
    for path, report in zip(traces, reports, strict=True):
        wanted = set(frames)
        for e in report["events"]:
            wanted.update((e["first_alert"], e["early_alert"]))
        with path.open(encoding="utf-8-sig") as file:
            rows = {i: json.loads(line)["rows"] for i, line in enumerate(file) if i in wanted}
        samples.append(rows)
        issued = [list(_alerts(e, rows)) for e in report["events"]]
        notices.append(issued)
        for event, items in zip(report["events"], issued, strict=True):
            for _, i, _, box, _ in items:
                zooms.setdefault(i, []).extend((event["target"], box))
    summary = "".join(_summary(*row) for row in zip(versions, reports, normals, strict=True))
    nav = "".join(f'<a href="#{e["id"]}">{e["id"]}</a>' for e in events)
    regions = {i: _region(boxes) for i, boxes in zooms.items()}
    regions.update(dict.fromkeys(frames, (0, 0, WIDTH, HEIGHT)))
    regions = dict(sorted(regions.items()))
    images = _snapshots(video, labels["source"], regions)
    definitions = []
    for (i, (x, y, w, h)), png in zip(regions.items(), images, strict=True):
        definitions.append(f'<image id="img-{i}" x="{x}" y="{y}" width="{w}" height="{h}" '
                           f'href="data:image/png;base64,{png}"/>')
    cards = []
    for j, e in enumerate(events):
        key, i = e["id"], frames[j]
        panels = "".join(_panel(name, dict(r["events"][j], representative=i), rows[i], issued[j])
                         for name, r, rows, issued in zip(
                             versions, reports, samples, notices, strict=True))
        material = "玻璃区域" if e["glass50"] else "其他区域"
        cards.append(f"""<article id="{key}"><h2>{key} · {escape(e['description'])}</h2>
<small>{material} · 标注窗 {e['start']}–{e['end']} 帧 · 代表帧 {i}</small>
<div class="grid">{panels}</div>
<details><summary>查看第 {i} 帧完整原图</summary><svg viewBox="0 0 {WIDTH} {HEIGHT}">
<use href="#img-{i}"/></svg></details><a href="#top">回到总览</a></article>""")
    with output.open("x", encoding="utf8") as file:
        file.write(_HEADER + summary + "</table><nav>" + nav + "</nav></header>")
        file.write('<svg width="0" height="0" aria-hidden="true"><defs>')
        file.writelines(definitions)
        file.write("</defs></svg>")
        file.writelines(cards)
        file.write("</body></html>")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=Path, default=GROUPS)
    parser.add_argument("--video", type=Path, default=VIDEO)
    for option in ("baseline", "candidate", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--normal-baseline", type=Path)
    parser.add_argument("--normal-candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        render(**vars(args))
    except (ValueError, OSError, KeyError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
