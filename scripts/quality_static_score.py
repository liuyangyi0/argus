"""Score complete 30 Hz offline traces on the existing static or normal recording.

Each line has i (0-based) and rows of track, box (original 1920x1080 xyxy),
and alert. Tracks retain their identity and can emit at most one final alert.
The static reference contains one coarse box per inclusive time window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

FPS = 30
STATIC_FRAMES = 35_999
MIN_IOU = 0.30


def _box(box):
    return (isinstance(box, list) and len(box) == 4
            and all(type(v) in (int, float) for v in box)
            and 0 <= box[0] < box[2] <= 1920 and 0 <= box[1] < box[3] <= 1080)


def _iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return width * height / (area_a + area_b - width * height)


def _events(groups_path):
    groups = json.loads(Path(groups_path).read_bytes())
    events = groups.get("events") if isinstance(groups, dict) else None
    ids = [f"S{i:02}" for i in range(1, 11)]
    if not isinstance(events, dict) or events.keys() != set(ids):
        raise ValueError("expected all ten static events")
    result = []
    previous = -1
    for key in ids:
        e = events[key]
        if not (isinstance(e, dict) and e.get("id") == key and _box(e.get("raw"))
                and type(e.get("glass50")) is bool and type(e.get("start")) is int
                and type(e.get("end")) is int and previous < e["start"] <= e["end"] < STATIC_FRAMES):
            raise ValueError(f"invalid static reference for {key}")
        previous = e["end"]
        result.append(dict(
            id=key, glass=e["glass50"], start=e["start"], end=e["end"], target=e["raw"],
            located=False, first_location=None, matched_frames=0,
            best_iou=0.0, best_frame=None, best_track=None, best_box=None,
            hit=False, first_alert=None, first_track=None, first_iou=None, delay_s=None,
            early_alert=None, early_track=None, early_delay_s=None, early_iou=None,
            issued_alert=None, issued_track=None, issued_iou=None,
            issued_frames=0, issued_frames50=0, issued_possible=0,
        ))
    return result


def _observe(event, i, row, alerts):
    """Score single boxes. Never award a notice for a later improvement to its box."""
    box, track = row["box"], row["track"]
    iou = _iou(box, event["target"])
    if iou > event["best_iou"]:
        event.update(best_iou=iou, best_frame=i, best_track=track, best_box=box)
    if iou < MIN_IOU:
        return False
    if not event["located"]:
        event.update(located=True, first_location=i)
    if row["alert"] and not event["hit"]:
        event.update(hit=True, first_alert=i, first_track=track, first_iou=iou,
                     delay_s=round((i - event["start"]) / FPS, 4))
    # An already-alerted track can still cover the object throughout the window.
    if track in alerts:
        frame, old_box = alerts[track]
        initial_iou = _iou(old_box, event["target"])
        # A separate diagnostic. The actual issuing box and the continuing
        # track must both match. Do not let another track fill gaps afterwards.
        if initial_iou >= MIN_IOU:
            if event["issued_alert"] is None or frame < event["issued_alert"]:
                event.update(issued_alert=frame, issued_track=track, issued_iou=initial_iou,
                             issued_frames=0, issued_frames50=0,
                             issued_possible=event["end"] - max(frame, event["start"]) + 1)
            if track == event["issued_track"]:
                event["issued_frames"] += 1
                event["issued_frames50"] += int(iou >= .50)
        if frame < event["start"] and (
            event["early_alert"] is None or frame < event["early_alert"]
        ):
            event.update(early_alert=frame, early_track=track,
                         early_delay_s=round((frame - event["start"]) / FPS, 4),
                         early_iou=initial_iou)
    return True


def _score(path, expected_frames, events):
    if type(expected_frames) is not int or expected_frames < 1:
        raise ValueError("expected a positive frame count")
    tracks, alerts = set(), {}
    count = 0
    with Path(path).open(encoding="utf-8-sig") as src:
        for i, line in enumerate(src):
            data = json.loads(line)
            if not (i < expected_frames and isinstance(data, dict)
                    and type(data.get("i")) is int and data["i"] == i
                    and isinstance(data.get("rows"), list)):
                raise ValueError(f"invalid or out-of-order frame, expected {i}")
            event = next((e for e in events if e["start"] <= i <= e["end"]), None)
            seen, matched = set(), False
            for row in data["rows"]:
                if not (isinstance(row, dict) and type(row.get("track")) is int
                        and type(row.get("alert")) is bool and _box(row.get("box"))):
                    raise ValueError(f"invalid track, alert or box at frame {i}")
                track = row["track"]
                if track in seen or (row["alert"] and track in alerts):
                    raise ValueError(f"duplicate track or alert at frame {i}, track {track}")
                seen.add(track)
                tracks.add(track)
                if row["alert"]:
                    alerts[track] = (i, row["box"])
                if event is not None and _observe(event, i, row, alerts):
                    matched = True
            if matched:
                event["matched_frames"] += 1
            count += 1
    if count != expected_frames:
        raise ValueError(f"expected {expected_frames} frames, found {count}")
    return dict(frames=count, fps=FPS, tracks=len(tracks), alerts=len(alerts),
                alert_frames=[i for i, _ in alerts.values()])


def score_static(path, groups_path):
    """Return per-window localization, same-frame alerts and separate early responses."""
    events = _events(groups_path)
    report = _score(path, STATIC_FRAMES, events)
    report.update(events=events, min_iou=MIN_IOU)
    for key, subset in (("", events), ("glass_", [e for e in events if e["glass"]])):
        report[key + "total"] = len(subset)
        report[key + "located"] = sum(e["located"] for e in subset)
        report[key + "hits"] = sum(e["hit"] for e in subset)
        report[key + "early"] = sum(e["early_alert"] is not None for e in subset)
    return report


def score_normal(path, expected_frames):
    """Every final alert counts on this known-normal 30 Hz clip."""
    report = _score(path, expected_frames, [])
    report["alerts_per_hour"] = round(report["alerts"] * 3600 * FPS / expected_frames, 4)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--groups", type=Path)
    mode.add_argument("--normal-frames", type=int)
    args = parser.parse_args(argv)
    try:
        result = (score_static(args.trace, args.groups) if args.groups
                  else score_normal(args.trace, args.normal_frames))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
