"""Exercise the ordered primary fast replay independently of the old grade totals."""

import io
import json

import numpy as np
import pytest

from scripts import check_normal_fast_recovery as replay


def _diag(i, rows=None, *, fraction=0, reason=""):
    fast = dict(candidates=sum(c["selected"] for c in rows or ()), motion_fraction=fraction)
    if rows is not None:
        fast["review_candidates"] = rows
    return dict(
        i=i,
        fast=fast,
        outcome="normal",
        reason=reason,
        shadow="observed",
        motion_extra=0,
        recovery_paths=[],
        part="continuous",
    )


def _cell(x, selected=False):
    return dict(
        bbox=[x, 100, x + 16, 120], centroid=[x + 8, 110], confidence=0.55, selected=selected
    )


def test_archive_cold_start_global_and_streak_are_distinct():
    assert replay._inputs(_diag(0), True) == (None, "warmup")
    assert replay._inputs(_diag(1, []), False) == ([], "observed")
    assert replay._inputs(_diag(2, fraction=0.03, reason="global_motion"), False) == (
        None,
        "global_motion",
    )
    assert replay._inputs(_diag(3, fraction=0.01), False) == (None, "scene_streak")
    assert replay._inputs(dict(outcome="blocked", fast=None), False) == (None, "blocked")
    with pytest.raises(ValueError):
        replay._inputs(_diag(4), False)
    with pytest.raises(ValueError):
        replay._inputs(_diag(5, [], reason="low_light"), False)
    incomplete = _diag(6, [_cell(20, True)])
    incomplete["fast"]["candidates"] = 0
    with pytest.raises(ValueError):
        replay._inputs(incomplete, False)


@pytest.mark.parametrize("mode", ["weak", "temporal", "both", "native"])
def test_proposals_measured_before_arbitration_even_with_zero_archived_alerts(mode):
    frames = []
    for i, x in enumerate([None] * 7 + [20, 50, 80]):
        image = np.full((270, 480, 3), 60, dtype=np.uint8)
        rows = None if not i else []
        if x is not None:
            if mode != "weak":
                image[100:120, x : x + 16] = 230
            if mode != "temporal":
                rows = [_cell(x, mode == "native")]
        frames.append((_diag(i, rows), image))
    out = io.StringIO()
    counts = replay._replay(frames, out, 18, "camera")
    assert counts["frames"] == len(frames)
    assert counts["archived_paths"] == 0
    assert counts["weak_paths"] == int(mode in ("weak", "both"))
    assert counts["temporal_paths"] == int(mode != "weak")
    assert counts["new_paths"] == int(mode != "native")
    records = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r["i"] for r in records] == list(range(len(frames)))
    if mode != "native":
        assert records[-1]["paths"][0]["recovery_origin"] == (
            "temporal_three_points" if mode == "temporal" else "three_points"
        )


class _Capture:
    def __init__(self):
        self.i = 0

    def read(self):
        image = np.full((5, 8, 3), self.i, dtype=np.uint8)
        self.i += 1
        return True, image

    def get(self, _):
        return self.i

    def grab(self):
        return False


def test_parallel_registration_preserves_order_and_rejects_missing_frame(monkeypatch):
    monkeypatch.setattr(replay, "SIZE", (8, 5))
    monkeypatch.setattr(replay, "FRAMES", 8)
    rows = [dict(_diag(i), scene="stable", alignment=[0.0, 0.0]) for i in range(8)]
    items = list(replay._frames(_Capture(), rows, 2, 5))
    assert [(d["i"], int(im[0, 0, 0])) for d, im in items] == [(i, i) for i in range(8)]
    with pytest.raises(ValueError):
        list(replay._frames(_Capture(), rows[:-1], 2, 5))
    rows[3]["i"] = 2
    with pytest.raises(ValueError, match="wrong frame"):
        list(replay._frames(_Capture(), rows, 2, 5))
