"""Offline scoring checks with a synthetic trace and the 30 Hz cabinet protocol."""

import json

import pytest

from scripts import quality_static_score as score

BOX = [10, 10, 110, 110]


def _row(track=0, box=BOX, alert=False):
    return dict(track=track, box=box, alert=alert)


def _trace(tmp_path, frames):
    trace = tmp_path / "trace.jsonl"
    with trace.open("w", encoding="utf8") as out:
        for frame in frames:
            out.write(json.dumps(frame) + "\n")
    return trace


def _groups(tmp_path):
    events = {}
    for n in range(1, 11):
        key = f"S{n:02}"
        events[key] = dict(id=key, raw=BOX, aligned=[400, 100, 500, 200],
                           start=100 * n, end=100 * n + 30, glass50=n in {6, 8, 9})
    path = tmp_path / "groups.json"
    path.write_text(json.dumps(dict(events=events)), encoding="utf8")
    return path


def test_complete_static_trace_preserves_timing_and_single_box_rule(tmp_path):
    small = [10, 10, 35, 110]
    rows = {
        100: [_row(1, [10, 10, 40, 110], True)],  # exactly 0.30
        101: [_row(1), _row(2)],
        102: [_row(3, alert=True)],
        199: [_row(4, alert=True)],  # this track never matches inside S02
        200: [_row(5, small, True)],
        201: [_row(5)],  # the corrected box cannot revise the earlier alert
        300: [_row(6, small), _row(7, [85, 10, 110, 110])],
        630: [_row(8, alert=True)],  # inclusive end
        831: [_row(9, alert=True)],  # one frame too late
        870: [_row(10, alert=True)],
        901: [_row(10)],  # same track, first alert before S09
        902: [_row(10)],
    }
    path = _trace(tmp_path, (dict(i=i, rows=rows.get(i, [])) for i in range(35_999)))
    result = score.score_static(path, _groups(tmp_path))
    assert (result["frames"], result["tracks"], result["alerts"]) == (35_999, 10, 7)
    assert (result["total"], result["located"], result["hits"], result["early"]) == (10, 4, 2, 1)
    assert (result["glass_total"], result["glass_located"], result["glass_hits"]) == (3, 2, 1)
    assert result["glass_early"] == 1
    a, b, c, _, _, f, _, h, j, _ = result["events"]
    assert a["first_iou"] == 0.3 and a["first_alert"] == 100 and a["delay_s"] == 0
    assert (a["best_iou"], a["best_frame"], a["matched_frames"]) == (1, 101, 3)
    assert (a["issued_frames"], a["issued_frames50"], a["issued_possible"]) == (2, 1, 31)
    assert b["located"] and not b["hit"] and b["early_alert"] is None
    assert b["issued_alert"] is None
    assert c["best_iou"] == 0.25 and not c["located"]
    assert f["hit"] and f["delay_s"] == 1
    assert not h["located"]
    assert (j["early_alert"], j["early_track"], j["early_delay_s"]) == (870, 10, -1)
    assert j["first_alert"] is None and not j["hit"] and j["matched_frames"] == 2
    assert (j["issued_alert"], j["issued_track"], j["issued_frames"]) == (870, 10, 2)
    assert j["issued_possible"] == 31


def test_normal_cli_counts_two_alerts_in_one_frame(tmp_path, capsys):
    trace = _trace(tmp_path, [dict(i=0, rows=[_row(0, alert=True), _row(1, alert=True)]),
                              dict(i=1, rows=[_row()])])
    score.main([str(trace), "--normal-frames", "2"])
    result = json.loads(capsys.readouterr().out)
    assert result["alerts"] == 2 and result["alert_frames"] == [0, 0]
    assert result["alerts_per_hour"] == 108_000


@pytest.mark.parametrize("row", [
    _row(True), _row(0, alert=1), _row(0, [0, 0, 0, 1]), _row(0, [0, 1, 2, 1081]),
    _row(0, [0, 1, 1921, 9]), _row(0, [0, 0, float("nan"), 4]), {}, None,
])
def test_invalid_rows(tmp_path, row):
    with pytest.raises(ValueError):
        score.score_normal(_trace(tmp_path, [dict(i=0, rows=[row])]), 1)


@pytest.mark.parametrize("indices", [[], [0], [0, 2], [0, 0], [1, 0], [False, 1], [0, 1, 2]])
def test_rejects_incomplete_or_out_of_order_records(tmp_path, indices):
    with pytest.raises(ValueError):
        score.score_normal(_trace(tmp_path, [dict(i=i, rows=[]) for i in indices]), 2)


@pytest.mark.parametrize("rows", [[[_row(), _row()]], [[_row(alert=True)], [_row(alert=True)]]])
def test_rejects_duplicate_tracks_or_notices(tmp_path, rows):
    path = _trace(tmp_path, [dict(i=i, rows=r) for i, r in enumerate(rows)])
    with pytest.raises(ValueError, match="duplicate"):
        score.score_normal(path, len(rows))


def test_cannot_ignore_a_missing_annotation_or_overlapping_window(tmp_path):
    groups = _groups(tmp_path)
    obj = json.loads(groups.read_bytes())
    obj["events"]["S02"]["start"] = 130
    groups.write_text(json.dumps(obj), encoding="utf8")
    with pytest.raises(ValueError, match="S02"):
        score.score_static(tmp_path / "missing", groups)
    del obj["events"]["S02"]
    groups.write_text(json.dumps(obj), encoding="utf8")
    with pytest.raises(ValueError, match="ten"):
        score.score_static(tmp_path / "missing", groups)
