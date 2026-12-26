"""Review uses source-aligned representative frames and independently scored notices."""

import base64
import hashlib
import json

import numpy as np
import pytest

from scripts import quality_static_review as review


def _trace(path, rows):
    path.write_text("".join(json.dumps(dict(i=i, rows=rows.get(i, []))) + "\n" for i in range(42)))
    return path


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(review.score, "STATIC_FRAMES", 42)
    monkeypatch.setattr(review, "NORMAL_FRAMES", 42)
    target = [5, 10, 105, 110]
    data = {}
    for n in range(1, 11):
        key = f"S{n:02}"
        start = 4 * n - 2
        data[key] = dict(id=key, glass50=n == 1, description="<b>test</b>", raw=target,
                         start=start, end=start + 2, representative=start + 1)
    groups = tmp_path / "groups.json"
    groups.write_text(json.dumps(dict(events=data, source="digest")))
    args = dict(video=tmp_path / "clip", groups=groups, output=tmp_path / "review.html")
    notice = dict(track=4, alert=True, box=target)
    delayed = dict(track=4, alert=False, box=target)
    args["baseline"] = _trace(tmp_path / "old", {1: [notice], 3: [delayed]})
    args["candidate"] = _trace(tmp_path / "new", {2: [notice], 3: [
        dict(track=9, alert=False, box=[5, 10, 15, 110]),
        dict(track=7, alert=False, box=[500, 500, 510, 600]),
    ]})
    args["normal_baseline"] = _trace(tmp_path / "n-old", {1: [notice]})
    args["normal_candidate"] = _trace(tmp_path / "n-new", {})

    def encoded(video, source, indices):
        assert video == args["video"] and source == "digest"
        assert indices == list(range(3, 40, 4))
        for frame in indices:
            yield base64.b64encode(bytes([frame])).decode("ascii")

    monkeypatch.setattr(review, "_snapshots", encoded)
    return args


def test_standalone_source_and_notice_separation(pair):
    review.render(**pair)
    html = pair["output"].read_text(encoding="utf8")
    assert html.count("data:image/png;base64,") == 10
    assert "https:" not in html and "<script" not in html
    assert "&lt;b&gt;test&lt;/b&gt;" in html and "<b>test" not in html
    assert "1 条，" in html and "0 条，" in html
    first = html.split('<article id="S02">')[0]
    assert first.count('<use href="#img-S01"') == 3
    assert first.count('class="truth"') == first.count('class="candidate"') == 2
    assert "代表帧 3" in first and "最佳单框 IoU 1.000" in first
    assert "最佳单框 IoU 0.100" in first and "窗内首报</dt><dd>第 2 帧" in first
    assert "窗内首报</dt><dd>未命中" in first and "第 1 帧，提前 0.03 秒" in first
    with pytest.raises(FileExistsError):
        review.render(**pair)


def test_invalid_coverage_never_publishes(pair):
    del pair["normal_baseline"]
    with pytest.raises(ValueError, match="normal traces"):
        review.render(**pair)
    del pair["normal_candidate"]
    pair["candidate"].write_text("")
    with pytest.raises(ValueError, match="expected 42 frames"):
        review.render(**pair)
    assert not pair["output"].exists()


def test_wrong_representative_refused(pair):
    labels = json.loads(pair["groups"].read_bytes())
    labels["events"]["S02"]["representative"] = 3
    pair["groups"].write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="representative"):
        review.render(**pair)
    assert not pair["output"].exists()


@pytest.mark.parametrize("box", ([0, 0, 50, 30], [1200, 900, 1920, 1080], [50, 20, 500, 500]))
def test_clamped_zoom(box):
    x, y, w, h = map(float, review._window(box).split())
    assert 0 <= x <= box[0] < box[2] <= x + w <= 1920
    assert 0 <= y <= box[1] < box[3] <= y + h <= 1080
    assert w / h == pytest.approx(4 / 3)


def test_capture_identity_pixel_fidelity_and_cleanup(tmp_path, monkeypatch):
    video = tmp_path / "camera"
    video.write_bytes(b"abc")
    with pytest.raises(ValueError, match="hash mismatch"):
        list(review._snapshots(video, "bad", [57]))

    class FakeCapture:
        released = False
        index = None

        def isOpened(self):
            return True

        def set(self, key, frame):
            assert key == review.cv2.CAP_PROP_POS_FRAMES
            self.index = frame
            return True

        def read(self):
            frame = np.full((1080, 1920, 3), self.index, dtype=np.uint8)
            self.index += 1
            return True, frame

        def get(self, key):
            return {review.cv2.CAP_PROP_POS_FRAMES: self.index,
                    review.cv2.CAP_PROP_FRAME_COUNT: review.score.STATIC_FRAMES,
                    review.cv2.CAP_PROP_FPS: review.score.FPS}[key]

        def release(self):
            self.released = True

    camera = FakeCapture()
    monkeypatch.setattr(review.cv2, "VideoCapture", lambda path: camera)
    image, = review._snapshots(video, hashlib.sha256(b"abc").hexdigest(), [57])
    png = np.frombuffer(base64.b64decode(image), dtype=np.uint8)
    assert np.all(review.cv2.imdecode(png, 1) == 57)
    assert camera.released
