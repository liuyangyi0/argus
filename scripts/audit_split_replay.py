"""Reconcile one full split-lane replay against its frame logs, without CUDA or video access."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _lines(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _p95(values: list[float]) -> float:
    return round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 3)


def audit(folder: Path) -> dict[str, Any]:
    """Check conservation of frames and work, including skipped and coalesced inputs."""
    meta = json.loads((folder / "result.json").read_bytes())
    _require(meta["complete"] is True and meta["eof"] is True, "incomplete replay")
    _require(
        meta["backend"] == {"expected": "torch-cuda", "actual": "torch-cuda"},
        "expected a verified torch-cuda run",
    )
    pub = json.loads((folder / "published.json").read_bytes())
    n = len(pub)
    _require(n > 0 and n == meta["input_frames"], "input count mismatch")
    last_pts = 0.0
    for i, (index, pts, published) in enumerate(pub):
        _require(
            i == index and math.isfinite(pts) and pts >= last_pts and math.isfinite(published),
            f"invalid publication at {i}",
        )
        last_pts = pts
    fast = _lines(folder / "timings.jsonl")
    slow = _lines(folder / "slow.jsonl")
    lost = meta["dropped"]
    _require(lost == sorted(set(lost)) and all(0 <= i < n for i in lost), "invalid dropped IDs")
    missing = set(lost)
    _require(
        [r["i"] for r in fast] == [i for i in range(n) if i not in missing]
        and len(fast) == meta["fast_frames"] > 0,
        "fast frame accounting mismatch",
    )
    _require(0 < meta["peak_q"] <= meta["capacity"], "invalid queue watermark")
    _require(all(0 <= r["q"] <= meta["peak_q"] for r in fast), "invalid queue depth")
    offered = {r["i"] for r in fast if r["pass_slow"]}
    chosen = [r["i"] for r in slow]
    _require(
        len(offered) == meta["slow_offered"]
        and chosen == sorted(set(chosen))
        and set(chosen) <= offered
        and len(chosen) == meta["slow_frames"] > 0
        and len(offered) - len(chosen) == meta["slow_replaced"],
        "slow frame accounting mismatch",
    )
    for name, rows in (("fast", fast), ("slow", slow)):
        previous = 0.0
        alerts = 0
        for r in rows:
            i = r["i"]
            _require(
                r["pts"] == pub[i][1]
                and max(previous, pub[i][2]) <= r["start"] <= r["end"]
                and math.isfinite(r["end"]),
                f"{name} clock mismatch at {i}",
            )
            previous = r["end"]
            for event in r["alerts"]:
                _require(
                    event["frame_number"] == i
                    and (event["detection_type"] == "projectile") == (name == "fast"),
                    f"misattributed {name} notification at {i}",
                )
                alerts += 1
        _require(alerts == meta[f"{name}_alerts"], f"{name} notification count mismatch")

    elapsed = fast[-1]["end"]
    called = sum(r["fast_called"] for r in fast)
    _require(elapsed == meta["fast_elapsed"] > 0 and called == meta["fast_called"], "fast totals")
    views = sum(r["views"] for r in slow)
    _require(views == meta["cuda_views"] > 0, "CUDA view total mismatch")
    for r in slow:
        # RC1 pyramid of 28 views per inference. Calibration frames may have zero calls.
        _require(
            r["views"] == 28 * len(r["calls"]) and all(c[1] is False for c in r["calls"]),
            f"incomplete CUDA inference at {r['i']}",
        )
    return {
        "run": folder.name,
        "source_sha256": meta["video_sha256"],
        "model_sha256": meta["model_sha256"],
        "gpu": meta["gpu"],
        "input": n,
        "received": len(fast),
        "guard_skipped": len(fast) - called,
        "fast_called": called,
        "fast_fps": round(called / elapsed, 4),
        "dropped": len(lost),
        "drop_pct": round(len(lost) * 100 / n, 5),
        "peak_queue": meta["peak_q"],
        "capacity": meta["capacity"],
        "fast_p95_ms": _p95([(r["end"] - r["pts"]) * 1000 for r in fast]),
        "wait_p95_ms": _p95([(r["start"] - r["pts"]) * 1000 for r in fast]),
        "slow_offered": len(offered),
        "slow_consumed": len(slow),
        "slow_replaced": meta["slow_replaced"],
        "slow_p95_ms": _p95([(r["end"] - r["pts"]) * 1000 for r in slow]),
        "cuda_calls": views // 28,
        "fast_notifications": meta["fast_alerts"],
        "slow_notifications": meta["slow_alerts"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        result = [audit(folder) for folder in args.runs]
    except (OSError, ValueError, IndexError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
