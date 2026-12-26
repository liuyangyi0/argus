"""Reconcile one full split-lane replay against its frame logs, without CUDA or video access."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol


def _lines(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            _require(isinstance(row, dict), f"invalid row {path.name}:{line_number}")
            yield row


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _p95(values: list[float]) -> float:
    values.sort()
    return round(values[math.ceil(len(values) * 0.95) - 1], 3)


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _check_row(name: str, row: dict[str, Any], pub: list, previous_end: float) -> int:
    i = row["i"]
    _require(type(i) is int and 0 <= i < len(pub), f"invalid {name} frame ID")
    _require(
        all(_number(row[k]) for k in ("pts", "start", "end"))
        and row["pts"] == pub[i][1]
        and max(previous_end, pub[i][2]) <= row["start"] <= row["end"],
        f"{name} clock mismatch at {i}",
    )
    if "ms" in row:
        _require(
            _number(row["ms"])
            and math.isclose(row["ms"], 1000 * (row["end"] - row["start"]), abs_tol=1e-3),
            f"{name} duration mismatch at {i}",
        )
    _require(isinstance(row["alerts"], list), f"invalid {name} alerts at {i}")
    for event in row["alerts"]:
        _require(
            isinstance(event, dict)
            and type(event["frame_number"]) is int and event["frame_number"] == i
            and isinstance(event["detection_type"], str) and bool(event["detection_type"])
            and (event["detection_type"] == "projectile") == (name == "fast"),
            f"misattributed {name} notification at {i}",
        )
    return i


def audit(folder: Path) -> dict[str, Any]:
    """Check conservation of frames and work, including skipped and coalesced inputs."""
    return _audit(folder, {})


class _SlowPolicy(Protocol):
    """Only the handoff policy differs between split-lane replay formats."""

    def on_fast(self, row: dict) -> None: ...
    def on_slow(self, row: dict, previous_end: float) -> None: ...
    def verify(self, meta: dict) -> None: ...


class _LatestOnly:
    """Bounds on when each frame could have left a single pending slot."""

    def __init__(self):
        self.offered: dict[int, tuple[float, float]] = {}
        self.last_offer = self.superseded = None
        self.chosen = -1

    def on_fast(self, row: dict) -> None:
        # An offer occurs after its fast end and before the next fast start.
        # Only that next start proves the previous pending frame was displaced
        # if the slow worker was still busy. Its actual dequeue time is unknown.
        if self.superseded is not None:
            first, _ = self.offered[self.superseded]
            self.offered[self.superseded] = (first, row["start"])
            self.superseded = None
        if row["pass_slow"]:
            self.superseded, self.last_offer = self.last_offer, row["i"]
            self.offered[row["i"]] = (row["end"], math.inf)

    def on_slow(self, row: dict, previous_end: float) -> None:
        i = row["i"]
        _require(i in self.offered, f"unexpected slow frame at {i}")
        earliest_offer, latest_dequeue = self.offered[i]
        _require(row["start"] >= earliest_offer, f"slow frame started before fast completion at {i}")
        _require(previous_end <= latest_dequeue, f"slow frame already replaced at {i}")
        self.chosen = i

    def verify(self, meta: dict) -> None:
        # No later offer can replace the last pending slot before EOF.
        _require(
            len(self.offered) - meta["slow_frames"] == meta["slow_replaced"]
            and self.chosen == self.last_offer,
            "slow frame accounting mismatch",
        )


def _audit(folder: Path, timelines: dict[str, bytes]) -> dict[str, Any]:
    meta = json.loads((folder / "result.json").read_bytes())
    return _audit_lanes(folder, timelines, meta, _LatestOnly())


def _audit_lanes(
    folder: Path, timelines: dict[str, bytes], meta: dict, policy: _SlowPolicy,
) -> dict[str, Any]:
    _require(isinstance(meta, dict), "invalid replay metadata")
    _require(meta["complete"] is True and meta["eof"] is True, "incomplete replay")
    # Early split runners omitted 'sampled' but recorded the source stride.
    args = meta.get("args", {})
    _require(isinstance(args, dict), "invalid replay arguments")
    stride = args.get("stride", 1)
    _require(meta.get("sampled", False) is False and type(stride) is int and stride == 1,
             "sampled replay")
    for key in ("video_sha256", "model_sha256"):
        digest = meta[key]
        _require(
            isinstance(digest, str) and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest.lower()),
            f"invalid {key}",
        )
    _require(isinstance(meta["gpu"], str) and bool(meta["gpu"].strip()), "missing GPU")
    for key in (
        "input_frames", "fast_frames", "fast_called", "slow_frames", "slow_offered",
        "slow_replaced", "fast_alerts", "slow_alerts", "peak_q", "capacity", "cuda_views",
    ):
        _require(type(meta[key]) is int and meta[key] >= 0, f"invalid count: {key}")
    _require(
        meta["backend"] == {"expected": "torch-cuda", "actual": "torch-cuda"},
        "expected a verified torch-cuda run",
    )
    pub = json.loads((folder / "published.json").read_bytes())
    _require(isinstance(pub, list), "invalid publication log")
    n = len(pub)
    _require(n > 0 and n == meta["input_frames"], "input count mismatch")
    timeline = hashlib.sha256()
    for i, item in enumerate(pub):
        _require(isinstance(item, list) and len(item) == 3, f"invalid publication at {i}")
        index, pts, published = item
        _require(
            type(index) is int and i == index and _number(pts) and _number(published)
            and (pts == 0 if i == 0 else pts > pub[i - 1][1])
            and published >= pts and (i == 0 or published >= pub[i - 1][2]),
            f"invalid publication at {i}",
        )
        timeline.update(struct.pack(">d", pts))
    # Same source must retain its original variable-rate timestamps across runs.
    expected = timelines.setdefault(meta["video_sha256"].lower(), timeline.digest())
    _require(timeline.digest() == expected, f"source PTS changed in {folder.name}")
    lost = meta["dropped"]
    _require(
        isinstance(lost, list) and all(type(i) is int and 0 <= i < n for i in lost)
        and lost == sorted(set(lost)),
        "invalid dropped IDs",
    )
    missing = set(lost)
    _require(0 < meta["peak_q"] <= meta["capacity"], "invalid queue watermark")
    expected_frames = (i for i in range(n) if i not in missing)
    offered = 0
    fast_ms, wait_ms, slow_ms = [], [], []
    fast_end = 0.0
    called = fast_alerts = 0
    for row in _lines(folder / "timings.jsonl"):
        i = _check_row("fast", row, pub, fast_end)
        _require(i == next(expected_frames, None), "fast frame accounting mismatch")
        _require(type(row["q"]) is int and 0 <= row["q"] <= meta["peak_q"], "invalid queue depth")
        _require(
            type(row["fast_called"]) is bool and type(row["pass_slow"]) is bool,
            f"invalid fast routing at {i}",
        )
        _require(row["fast_called"] or not row["alerts"], f"alert without fast call at {i}")
        if "stages" in row:
            stages = row["stages"]
            _require(isinstance(stages, dict) and row["fast_called"] == ("motion" in stages)
                     and (not row["fast_called"] or
                          (_number(stages["motion"]) and stages["motion"] >= 0)),
                     f"fast stage mismatch at {i}")
        if "direct" in row:
            direct = row["direct"]
            _require(type(direct) is bool and not (direct and row["pass_slow"])
                     and (not row["fast_called"] or direct or row["pass_slow"]),
                     f"conflicting fast routing at {i}")
        if "decode_start" in row or "decoded" in row:
            _require(
                _number(row.get("decode_start")) and _number(row.get("decoded"))
                and pub[i][2] <= row["decode_start"] <= row["decoded"] <= row["start"],
                f"decode clock mismatch at {i}",
            )
        policy.on_fast(row)
        offered += row["pass_slow"]
        fast_end = row["end"]
        called += row["fast_called"]
        fast_alerts += len(row["alerts"])
        fast_ms.append(1000 * (fast_end - row["pts"]))
        wait_ms.append(1000 * (row["start"] - row["pts"]))
    _require(
        next(expected_frames, None) is None and len(fast_ms) == meta["fast_frames"] > 0,
        "fast frame accounting mismatch",
    )
    _require(fast_alerts == meta["fast_alerts"], "fast notification count mismatch")
    _require(
        _number(meta["fast_elapsed"]) and fast_end == meta["fast_elapsed"] > 0
        and called == meta["fast_called"] > 0,
        "fast totals",
    )

    slow_end = 0.0
    chosen = -1
    views = slow_alerts = 0
    for row in _lines(folder / "slow.jsonl"):
        i = _check_row("slow", row, pub, slow_end)
        _require(i > chosen, f"unexpected slow frame at {i}")
        policy.on_slow(row, slow_end)
        chosen = i
        slow_end = row["end"]
        slow_ms.append(1000 * (slow_end - row["pts"]))
        slow_alerts += len(row["alerts"])
        # The RC1 pyramid uses 28 views per inference. Some frames skip the model.
        calls = row["calls"]
        _require(
            isinstance(calls, list) and type(row["views"]) is int and row["views"] == 28 * len(calls)
            and all(
                isinstance(c, list) and len(c) == 3 and _number(c[0]) and c[0] >= 0
                and c[1] is False and _number(c[2]) for c in calls
            )
            and sum(c[0] for c in calls) <= 1000 * (slow_end - row["start"]) + 1e-3,
            f"incomplete CUDA inference at {i}",
        )
        views += row["views"]
    _require(
        offered == meta["slow_offered"] and len(slow_ms) == meta["slow_frames"] > 0,
        "slow frame accounting mismatch",
    )
    policy.verify(meta)
    _require(slow_alerts == meta["slow_alerts"], "slow notification count mismatch")
    _require(views == meta["cuda_views"] > 0, "CUDA view total mismatch")
    _require(
        _number(meta.get("elapsed")) and meta["elapsed"] >= max(fast_end, slow_end, pub[-1][2]),
        "replay ended before all work finished",
    )
    return {
        "run": folder.name,
        "source_sha256": meta["video_sha256"],
        "model_sha256": meta["model_sha256"],
        "gpu": meta["gpu"],
        "input": n,
        "received": len(fast_ms),
        "guard_skipped": len(fast_ms) - called,
        "fast_called": called,
        "fast_fps": round(called / fast_end, 4),
        "dropped": len(lost),
        "drop_pct": round(len(lost) * 100 / n, 5),
        "peak_queue": meta["peak_q"],
        "capacity": meta["capacity"],
        "fast_p95_ms": _p95(fast_ms),
        "wait_p95_ms": _p95(wait_ms),
        "slow_offered": offered,
        "slow_consumed": len(slow_ms),
        "slow_replaced": meta["slow_replaced"],
        "slow_p95_ms": _p95(slow_ms),
        "cuda_calls": views // 28,
        "fast_notifications": meta["fast_alerts"],
        "slow_notifications": meta["slow_alerts"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        timelines: dict[str, bytes] = {}
        result = [_audit(folder, timelines) for folder in args.runs]
        output = json.dumps(result, indent=2, allow_nan=False)
    except (OSError, ValueError, OverflowError, IndexError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(output)


if __name__ == "__main__":
    main()
