"""Differential checks for the temporal foreground pixel-count shortcuts."""

import cv2
import numpy as np
import pytest

from argus.prefilter.temporal_projectile import TemporalProjectile, _foreground

_SHAPE = (270, 480)
_THRESHOLD = 18


def _legacy(now, history, threshold):
    """Original mean-based gates and full component support, without pixel-count shortcuts."""
    a, b, c = history[0], history[2], history[4]
    ref = cv2.max(cv2.min(a, b), cv2.min(cv2.max(a, b), c))
    delta = cv2.absdiff(now, ref)
    raw = (delta > threshold).astype(np.uint8)
    tiles = raw.reshape(6, 45, 8, 60).mean(axis=(1, 3))
    if raw.mean() > 0.05 or np.count_nonzero(tiles > 0.01) > tiles.size // 3:
        return None
    if not raw.any():
        return []
    changed = cv2.absdiff(now, history[-1]) > threshold
    mask = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    found = []
    for label in np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 16) + 1:
        x, y, w, h, area = map(int, stats[label])
        if min(w, h) < 3 or max(w, h) > 120 or area < 0.12 * w * h:
            continue
        region = np.s_[y : y + h, x : x + w]
        support = (labels[region] == label) & (raw[region] != 0)
        count = np.count_nonzero(support)
        if count < 16 or 2 * np.count_nonzero(changed[region] & support) < count:
            continue
        yy, xx = map(np.sort, np.nonzero(support))
        rank = count // 40
        box = (x + xx[rank], y + yy[rank], x + xx[-rank - 1] + 1, y + yy[-rank - 1] + 1)
        cx, cy = map(float, centers[label])
        center = (cx + 0.5, cy + 0.5)
        if not (box[0] <= center[0] < box[2] and box[1] <= center[1] < box[3]):
            continue
        confidence = 0.45 + 0.55 * float(delta[region][support].mean()) / 255
        found.append((area, box, center, confidence))
    return sorted(found, key=lambda row: -row[0])[:5]


def _compare(now, history=None, threshold=_THRESHOLD):
    if history is None:
        history = [np.zeros_like(now)] * 6
    actual = _foreground(now, history, threshold)
    assert actual == _legacy(now, history, threshold)
    return actual


def _distributed(counts):
    frame = np.zeros(_SHAPE, np.uint8)
    for idx, count in enumerate(counts):
        row, col = divmod(idx, 8)
        frame[row * 45 + 5, col * 60 + 5 : col * 60 + 5 + count] = _THRESHOLD + 1
    return frame


@pytest.mark.parametrize("count", [6479, 6480, 6481])
def test_strict_global_fraction(count):
    now = np.zeros(_SHAPE, np.uint8)
    now.flat[:count] = _THRESHOLD + 1
    assert _compare(now) == (None if count > 6480 else [])


@pytest.mark.parametrize(("counts", "reset"), [
    ([27] * 48, False),              # Exactly 1% in every tile.
    ([28] * 16 + [27], False),       # 475 pixels.
    ([29] * 16 + [12], False),       # 476 pixels but only 16 active tiles.
    ([28] * 17, True),               # Minimum possible distributed change.
    ([28] * 17 + [1], True),
    ([28] * 16 + [27] * 32, False),
])
def test_strict_distributed_fraction(counts, reset):
    frame = _distributed(counts)
    assert _compare(frame) == (None if reset else [])


@pytest.mark.parametrize(("support", "contrast", "expected"), [
    (0, 19, 0), (15, 19, 0), (16, 18, 0), (16, 19, 1), (17, 19, 1),
])
def test_initially_weak_local_target(support, contrast, expected):
    now = np.zeros(_SHAPE, np.uint8)
    now[110:114, 100:105].flat[:support] = contrast
    assert len(_compare(now)) == expected


@pytest.mark.parametrize("changed", [7, 8, 9])
def test_at_least_half_of_raw_support_changed(changed):
    now = np.zeros(_SHAPE, np.uint8)
    now[110:114, 100:104] = 19
    prev = now.copy()
    prev[110:114, 100:104].flat[:changed] = 0
    rows = _compare(now, [np.zeros_like(now)] * 5 + [prev])
    assert len(rows) == int(changed >= 8)


@pytest.mark.parametrize("threshold", [0, 18, 52, 255])
def test_randomized_images_match_original(threshold):
    rng = np.random.default_rng(930 + threshold)
    for n in (0, 3, 15, 16, 80, 275, 475, 476, 477, 500, 890, 1490, 6481, 12000):
        ref = rng.integers(10, 91, size=_SHAPE, dtype=np.uint8)
        history = [ref.copy() for _ in range(6)]
        history[2][:] = rng.integers(0, 256, size=_SHAPE, dtype=np.uint8)
        now = ref.copy()
        now.flat[rng.choice(now.size, n, replace=False)] = 222
        for _ in range(n % 9):
            x, y = rng.integers([0, 0], [461, 251])
            now[y : y + 8, x : x + 9] = 173
        _compare(now, history, threshold)


@pytest.mark.parametrize("distributed", [False, True])
def test_only_global_change_clears_short_history(distributed):
    stage = TemporalProjectile(_THRESHOLD)
    zero = np.zeros((*_SHAPE, 3), np.uint8)
    for i in range(6):
        assert stage.observe(zero, i, i / 30, can_emit=True) is None
    frame = _distributed([28] * 17 if distributed else [15])
    assert stage.observe(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), 6, 6 / 30, can_emit=True) is None
    assert len(stage.images) == (0 if distributed else 6)
    assert (stage.last is None) == distributed
