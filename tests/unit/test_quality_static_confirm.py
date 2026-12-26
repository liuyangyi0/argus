"""Pixel and evidence checks for offline static confirmation with synthetic input."""

import json

import cv2
import numpy as np
import pytest

from scripts import quality_static_confirm as confirm

BOX = [0, 0, 64, 64]


def _uniform(level):
    return np.full((64, 64, 3), level, np.uint8)


def _tag():
    image = _uniform(80)
    image[8:56, 8:56] = (10, 240, 10)
    image[16:40, 24:32] = 255
    return image


@pytest.mark.parametrize("surface", ["ordinary", "glass", "boundary"])
def test_dim_uniform_change_is_weak_on_all_surfaces(surface):
    stats = confirm.measure(_uniform(93), _uniform(100), BOX)
    assert confirm.decision(stats, surface) == "weak_change"


@pytest.mark.parametrize("surface", ["glass", "boundary"])
def test_lost_highlight_is_distinct_from_a_uniform_new_color(surface):
    old = _uniform(245)
    dim = confirm.measure(_uniform(80), old, BOX)
    assert dim["highlight"] == dim["strong"] == 1
    assert confirm.decision(dim, surface) == "lost_highlight"
    assert confirm.decision(dim, "ordinary") == "confirmed"
    flat = confirm.measure(_uniform(20), _uniform(140), BOX)
    assert confirm.decision(flat, surface) == "flat_reflection"


@pytest.mark.parametrize("surface", ["ordinary", "glass", "boundary"])
def test_new_colored_tag_survives_even_where_a_highlight_was_present(surface):
    stats = confirm.measure(_tag(), _uniform(245), BOX)
    assert stats["highlight"] > 0 and stats["novel_edge"] > 0
    assert confirm.decision(stats, surface) == "confirmed"


def test_chroma_change_can_supply_strong_evidence_at_constant_luminance():
    image = _uniform(150)
    image[16:48, 16:48] = (0, 255, 0)  # Y rounds to 150 in OpenCV.
    stats = confirm.measure(image, _uniform(150), BOX)
    assert stats["strong"] == .25 and stats["novel_edge"] == 0
    assert confirm.decision(stats, "ordinary") == "confirmed"


def test_unrelated_change_outside_the_proposal_cannot_confirm_it():
    image = np.concatenate([_uniform(80), _tag()], axis=1)
    stats = confirm.measure(image, np.full_like(image, 80), BOX)
    assert confirm.decision(stats, "glass") == "weak_change"


class _Video:
    """Minimal presentation-order decoder for tests using the real camera checks."""

    def __init__(self, frames):
        self.frames = frames
        self.pos = 0
        self.reads = []
        self.closed = False

    def isOpened(self):
        return not self.closed

    def get(self, key):
        return {cv2.CAP_PROP_POS_FRAMES: self.pos, cv2.CAP_PROP_FPS: 30,
                cv2.CAP_PROP_FRAME_COUNT: len(self.frames)}[key]

    def set(self, key, pos):
        assert key == cv2.CAP_PROP_POS_FRAMES
        self.pos = pos
        return True

    def read(self):
        self.reads.append(self.pos)
        self.pos += 1
        return True, self.frames[self.pos - 1]

    def release(self):
        self.closed = True


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


def _rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


@pytest.fixture
def replay(tmp_path):
    video = tmp_path / "fixture.bin"
    video.write_bytes(b"synthetic input only")
    run = tmp_path / "proposals"
    run.mkdir()
    for variant, track, box in (("control", 7, BOX), ("experiment", 9, [80, 0, 144, 64])):
        obs = dict(track=track, box=box, surface="glass")
        _write(run / f"{variant}.jsonl", [
            dict(i=0, rows=[]),
            dict(i=1, rows=[dict(obs, alert=False)]),
            dict(i=2, rows=[dict(obs, alert=True)]),
        ])
    manifest = dict(frames=3, video=confirm.digest(video),
                    before_sha=confirm.digest(run / "control.jsonl"),
                    after_sha=confirm.digest(run / "experiment.jsonl"))
    (run / "summary.json").write_text(json.dumps(manifest), encoding="utf8")
    original_threads = cv2.getNumThreads()
    try:
        yield video, run, tmp_path / "verified"
    finally:
        cv2.setNumThreads(original_threads)


def test_shared_frame_gives_independent_verdicts_and_preserves_tracks(replay, monkeypatch):
    video, run, dest = replay
    # Stationary background texture makes the registration unambiguous.
    ref = np.random.default_rng(12).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    ref[:64, :144] = 245
    frame = ref.copy()
    frame[:64, :64] = _uniform(80)
    frame[:64, 80:144] = _tag()
    cap = _Video([ref, ref, frame])
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: cap)
    confirm.confirm(video, run, dest)
    assert cap.reads == [0, 2] and cap.closed
    summary = json.loads((dest / "summary.json").read_bytes())
    assert summary["source"] == confirm.digest(video) and summary["frames"] == 3
    assert summary["control"] == {"lost_highlight": 1}
    assert summary["experiment"] == {"confirmed": 1}
    for name in ("control.jsonl", "experiment.jsonl"):
        expected = _rows(run / name)
        expected[2]["rows"][0]["alert"] = name == "experiment.jsonl"
        assert _rows(dest / name) == expected
        assert summary["outputs"][name] == confirm.digest(dest / name)
    notices = _rows(dest / "notices.jsonl")
    assert [(n["i"], n["version"], n["row"]["track"], n["check"]["verdict"]) for n in notices] == [
        (2, "control", 7, "lost_highlight"), (2, "experiment", 9, "confirmed"),
    ]


@pytest.mark.parametrize("changed", ["video", "control.jsonl", "experiment.jsonl"])
def test_mismatched_source_or_changed_trace_stops_before_decoding(replay, monkeypatch, changed):
    video, run, dest = replay
    path = video if changed == "video" else run / changed
    path.write_bytes(path.read_bytes() + b" ")
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: pytest.fail("unverified input decoded"))
    with pytest.raises(ValueError):
        confirm.confirm(video, run, dest)
    assert not dest.exists()


def test_bad_frame_index_rejected_even_with_matching_file_digest(replay, monkeypatch):
    video, run, dest = replay
    path = run / "experiment.jsonl"
    rows = _rows(path)
    rows[1]["i"] = 0
    _write(path, rows)
    manifest = run / "summary.json"
    meta = json.loads(manifest.read_bytes())
    meta["after_sha"] = confirm.digest(path)
    manifest.write_text(json.dumps(meta), encoding="utf8")
    cap = _Video([np.zeros((1080, 1920, 3), dtype=np.uint8)] * 3)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: cap)
    with pytest.raises(ValueError, match="frame mismatch"):
        confirm.confirm(video, run, dest)
    assert cap.closed and not (dest / "summary.json").exists()
