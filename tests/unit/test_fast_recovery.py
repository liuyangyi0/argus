"""Independent pixel evidence is required before a suppressed trajectory is recovered."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from argus.validation import fast_recovery
from argus.validation.replay_fast import add_fast


def _scene(x=None):
    frame = np.zeros((270, 480), np.uint8)
    if x is not None:
        frame[100:125, x : x + 25] = 180
    return frame


def test_local_motion_excludes_exposure_step_and_old_stationary_patch():
    bg = _scene()
    current = _scene(55)
    assert not fast_recovery._components(255 - bg, [bg, bg, bg])
    assert not fast_recovery._components(current, [bg, current, bg])
    assert not fast_recovery._components(bg, [current, bg, bg])
    ((box, dominance),) = fast_recovery._components(current, [bg, bg, bg])
    assert box == [220, 400, 320, 500] and dominance == 1


def _history(xs):
    bg = _scene()
    return {i: fast_recovery._components(_scene(x), [bg, bg, bg]) for i, x in enumerate(xs)}


def test_a_blocked_frame_cannot_be_recovered_by_a_pair_or_reversal():
    history = _history([100, 130, 100])
    assert fast_recovery._paths(1, history, set())[0]["kind"] == "local_pair"
    assert not fast_recovery._paths(1, history, {0})
    assert not fast_recovery._paths(1, history, {1})
    assert not fast_recovery._paths(2, history, {0, 1, 2})
    assert not fast_recovery._paths(2, _history([100, 103, 106]), {0, 1, 2})


def _archive(tmp_path, monkeypatch):
    # No positive annotations exist at evidence generation time.
    source = tmp_path / "test.mp4"
    source.write_bytes(b"fixture content")
    video_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    meta = {
        "video": source.name,
        "frames": 9,
        "nominal_fps": 30,
        "stride": 1,
        "source_sha256_prechecked": video_hash,
    }
    (tmp_path / "fast.done.json").write_text(json.dumps(meta))
    rows = [
        dict(i=i, state="global_motion" if i >= 6 else "excluded", fraction=0.02, p=[])
        for i in range(9)
    ]
    (tmp_path / "fast.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def measure(video, frames, selected):
        assert video == source and frames == 9 and selected == {6, 7, 8}
        return [(i + 6, points) for i, points in _history([100, 130, 160]).items()]

    monkeypatch.setattr(fast_recovery, "_measure", measure)
    fast_recovery.recover(tmp_path, tmp_path, "fast")


def test_edge_only_motion_is_held_until_one_observation_clears_the_border():
    from argus.validation.replay_fast import _clear_of_border

    path = [[0, 700, 180, 900], [4, 610, 164, 875], [1, 540, 112, 830]]
    assert not _clear_of_border(path)
    assert _clear_of_border(path + [[110, 450, 240, 700]])
    assert _clear_of_border([[1844, 176, 1920, 212], [1744, 176, 1860, 216]])


def test_opt_in_recovers_all_blocked_without_writing_back_or_backdating(tmp_path, monkeypatch):
    _archive(tmp_path, monkeypatch)
    reference = [
        {
            "id": 1,
            "passes": [{"start_frame": 6, "end_frame": 8, "confidence": "high", "boxed_frames": 3}],
            "boxes_by_frame": {
                "6": [400, 400, 500, 500],
                "7": [520, 400, 620, 500],
                "8": [640, 400, 740, 500],
            },
        }
    ]
    (tmp_path / "fast-reference.json").write_text(json.dumps(reference))
    before = (tmp_path / "fast.jsonl").read_bytes()
    overlays = []
    params = dict(
        normal=False,
        frames=9,
        fps=30,
        add_box=lambda *args: overlays.append(args),
        add_caption=lambda *args: None,
    )
    baseline = add_fast(tmp_path, **params)
    assert baseline["counts"]["path_hits"] == 0
    assert not [b for b in overlays if b[-1] == "kept"]
    result = add_fast(tmp_path, improved=True, **params)
    assert result["counts"]["path_hits"] == result["counts"]["local_triple"] == 1
    assert result["counts"]["raw_hits"] == 0 and result["counts"]["global_motion"] == 3
    assert [b for b in overlays if b[-1] == "kept"] == [(8, 9, [640, 400, 740, 500], "kept")]
    assert result["cases"][0]["at"] == 8 / 30
    assert (tmp_path / "fast.jsonl").read_bytes() == before


@pytest.mark.parametrize("bad", ["wrong_source", "altered_motion", "blocked_pair", "bad_frame"])
def test_reject_stale_or_inconsistent_local_evidence(tmp_path, monkeypatch, bad):
    _archive(tmp_path, monkeypatch)
    path = tmp_path / "improvement" / "fast" / "fast.recovery.json"
    data = json.loads(path.read_text())
    if bad == "wrong_source":
        data["source_sha256"] = "a" * 64
    if bad == "altered_motion":
        with (tmp_path / "fast.jsonl").open("a") as f:
            f.write("\n")
    if bad == "blocked_pair":
        data["paths"][0]["kind"] = "local_pair"
        data["paths"][0]["frame_ids"].pop()
        data["paths"][0]["boxes"].pop()
    if bad == "bad_frame":
        data["paths"][0]["frame_ids"][0] = 5
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        fast_recovery.load_recovery(tmp_path, "fast", 9, 30)
