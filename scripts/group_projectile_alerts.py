"""Group graded alerts, preserving the ungrouped log and the first report.

Use a fast-pass replay directory, or --normal with a complete continuous
30-minute normal replay. No detector is re-run and no candidate counts as
an alert. The input and output are separate directories.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from argus.alerts.projectile_incidents import ProjectileIncidents

if __package__:
    from .check_all_pass_regression import check_all_replay
    from .check_fast_pass_regression import FIXTURE, _require
    from .check_material_pass_regression import CONTROLS
else:
    from check_all_pass_regression import check_all_replay
    from check_fast_pass_regression import FIXTURE, _require
    from check_material_pass_regression import CONTROLS


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def _continuous(meta, diagnostics, rows, *, frames=54000, fps=30):
    """Require both logs in lockstep. Keep blocked frames in elapsed video time."""
    source = json.loads(CONTROLS.read_bytes())["source"]
    _require(meta["source"] == source, "wrong normal clip")
    _require(
        meta["frames"] == frames
        and meta["stats"]["captured"] == frames
        and meta["ranges"] == [["continuous", 0, frames - 1]]
        and meta.get("fps", fps) == fps
        and meta.get("processed_size", [1920, 1080]) == [1920, 1080]
        and meta["failures"] == 0,
        "expected complete, continuous normal replay without shadow failures",
    )
    for i, (d, row) in enumerate(zip(diagnostics, rows, strict=True)):
        _require(
            type(d["i"]) is int and type(row["i"]) is int and i == d["i"] == row["i"] < frames,
            f"invalid normal frame {i}",
        )
        _require(
            d["part"] == "continuous"
            and d["outcome"] in ("blocked", "normal", "alert")
            and not d["shadow"].startswith("error:"),
            f"invalid normal diagnostic {i}",
        )
        yield d, row


def _group(stream, dest, fps, shape, normal):
    merger = ProjectileIncidents()
    seen = set()
    before, after, reasons = Counter(), Counter(), Counter()
    outcomes, scenes, skips = Counter(), Counter(), Counter()
    count = 0
    for diag, row in stream:
        i, events = row["i"], row["alerts"]
        _require(isinstance(events, list) and not row.get("links"), f"invalid input at {i}")
        if normal:
            outcomes[diag["outcome"]] += 1
            scenes[diag["scene"]] += 1
            if diag["reason"]:
                skips[diag["reason"]] += 1
            if diag["outcome"] == "blocked":
                merger.reset()
        for a in events:
            uid = a["id"]
            _require(
                isinstance(uid, str)
                and uid
                and uid not in seen
                and a.get("frame_number", i) == i
                and isinstance(a["type"], str),
                f"invalid or duplicate alert at {i}",
            )
            seen.add(uid)
            before[a["type"]] += 1
        kept, links = merger.group(events, frame=i, timestamp=i / fps, shape=shape)
        after.update(a["type"] for a in kept)
        reasons.update(link["reason"] for link in links)
        print(json.dumps(dict(i=i, alerts=kept, links=links), allow_nan=False), file=dest)
        count += 1
    _require(before.total() == after.total() + reasons.total(), "unaccounted alert")
    report = dict(frames=count, before=before, after=after, merged=reasons)
    if normal:
        _require(count == 54000, "truncated normal replay")
        hours = count / fps / 3600
        unblocked = count - outcomes["blocked"]
        report.update(
            video_hours=hours,
            unblocked_frames=unblocked,
            unblocked_fraction=unblocked / count,
            unblocked_seconds=unblocked / fps,
            complete_coverage=unblocked == count,
            outcomes=outcomes,
            scenes=scenes,
            fast_skip_reasons=skips,
            fp_per_hour={
                name: dict(
                    total=counts.total() / hours,
                    by_type={k: counts[k] / hours for k in before.keys() | {"projectile"}},
                )
                for name, counts in (("before", before), ("after", after))
            },
        )
    return report


def group_replay(source: Path, output: Path, *, normal=False) -> dict:
    prefix = "negfast" if normal else "fast"
    meta = json.loads((source / f"{prefix}.json").read_bytes())
    _require(not meta.get("merge_projectiles"), "replay already grouped")
    if not normal:
        baseline = check_all_replay(source)
    fps = 30 if normal else json.loads(FIXTURE.read_bytes())["fps"]
    shape = tuple(reversed(meta.get("processed_size", [1920, 1080])))
    output.mkdir(parents=True, exist_ok=False)
    diagnostics = source / f"{prefix}-diagnostics.jsonl"
    raw = source / f"{prefix}-new.jsonl"
    with (
        diagnostics.open(encoding="utf8") as f,
        raw.open(encoding="utf8") as src,
        (output / raw.name).open("x", encoding="utf8") as dest,
    ):
        rows = map(json.loads, src)
        if normal:
            stream = _continuous(meta, map(json.loads, f), rows)
        else:
            stream = ((None, row) for row in rows)
        report = _group(stream, dest, fps, shape, normal)
    report["offline_overrides"] = meta.get("offline_overrides", {})
    meta.update(merge_projectiles=True, ungrouped=str(raw.resolve()))
    _write(output / f"{prefix}.json", meta)
    if not normal:
        shutil.copyfile(diagnostics, output / diagnostics.name)
        if (source / "startup-glass.png").exists():
            shutil.copyfile(source / "startup-glass.png", output / "startup-glass.png")
        grouped = check_all_replay(output)
        _write(output / "regression.json", grouped)
        report.update(
            before_gate=baseline,
            after_gate=grouped,
            preserved_first_ids=all(
                (a["first_match"], a["alert_id"]) == (b["first_match"], b["alert_id"])
                for a, b in zip(baseline["passes"], grouped["passes"], strict=True)
            ),
        )
        report["passed"] = (
            baseline["passed"] and grouped["passed"] and report["preserved_first_ids"]
        )
    _write(output / "comparison.json", report)
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--normal", action="store_true")
    args = cli.parse_args(argv)
    try:
        report = group_replay(args.source, args.output, normal=args.normal)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        cli.error(str(exc))
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_gate")}, indent=2))
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
