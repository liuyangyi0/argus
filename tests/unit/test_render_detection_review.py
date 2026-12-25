"""Protect the boundary between candidate diagnostics and final alerts."""

import csv
import json
import shutil
import subprocess

import pytest

from argus.validation.replay_report import write_review
from argus.validation.replay_video import Overlay, sha256, verify_video
from scripts.render_detection_review import _check_reference_windows, _metadata


def test_rough_labels_must_cover_each_manifest_window(tmp_path):
    labels = [{"start_sec": 1, "end_sec": 2}]
    reference = [{"id": 1, "passes": [{"start_frame": 31, "end_frame": 35}]}]
    (tmp_path / "fast-reference.json").write_text(json.dumps(reference))
    _check_reference_windows(tmp_path, "fast", labels, 30)
    with pytest.raises(ValueError):
        _check_reference_windows(tmp_path, "fast", labels * 2, 30)
    with pytest.raises(ValueError, match="annotated window"):
        _check_reference_windows(tmp_path, "fast", [{"start_sec": 2, "end_sec": 3}], 30)


def test_candidate_archive_checks_binding_and_stride(tmp_path):
    clip = {"id": "projectile1", "video": "clip.mp4"}
    meta = dict(
        clip_id="projectile1",
        video="clip.mp4",
        frames=30,
        nominal_fps=30,
        samples=30,
        stride=1,
        source_sha256_prechecked="a" * 64,
    )
    path = tmp_path / "fast.done.json"
    path.write_text(json.dumps(meta))
    assert _metadata(tmp_path, "fast", clip, "a" * 64, 30, 30) == {"fast": meta}
    with pytest.raises(ValueError, match="source_sha256"):
        _metadata(tmp_path, "fast", clip, "b" * 64, 30, 30)
    with pytest.raises(ValueError, match="clip_id"):
        _metadata(tmp_path, "fast", {**clip, "id": "other"}, "a" * 64, 30, 30)
    path.write_text(json.dumps(dict(meta, stride=2)))
    with pytest.raises(ValueError, match="stride"):
        _metadata(tmp_path, "fast", clip, "a" * 64, 30, 30)


def test_frame_edges_and_untrusted_captions():
    overlay = Overlay(35, 30, "静态异物", alerts=True)
    overlay.box(29, 30, (0, 0, 15, 15), "kept")
    assert "0:00:00.96,0:00:01.00" in overlay.lines[-1]
    overlay.caption(10, 11, "tag\n{\\p1}x")
    assert "\\p1" not in overlay.lines[-1]
    assert overlay.lines[-1].count("\n") == 1
    with pytest.raises(ValueError, match="interval"):
        overlay.box(34, 36, (1, 2, 3, 4), "raw")
    with pytest.raises(ValueError, match="box"):
        overlay.box(3, 4, (12, 2, 12, 4), "raw")
    with pytest.raises(ValueError, match="30 fps"):
        Overlay(100, 25, "快速目标", alerts=False)


def test_report_is_local_and_separates_modes(tmp_path):
    case = dict(id="C1", title="=cmd", start=0, end=1, at=0.2, status="miss", note="</script>")
    clip = dict(
        mode="alert",
        id="fast",
        title="快速目标",
        metrics=[],
        frames=30,
        fps=30,
        duration=1,
        cases=[case],
        video="fast.mp4",
    )
    write_review(tmp_path, [clip], make_highlights=True)
    html = (tmp_path / "index.html").read_text(encoding="utf8")
    assert "__REPLAY_JSON__" not in html and r"\u003c/script>" in html
    assert "alert" == json.loads((tmp_path / "review.json").read_text(encoding="utf8"))["mode"]
    with (tmp_path / "events.csv").open(encoding="utf-8-sig", newline="") as f:
        _, row = list(csv.reader(f))
    assert row[7] == "6" and row[8] == "'=cmd"
    assert "告警漏报" in row
    with pytest.raises(ValueError):
        write_review(tmp_path, [clip, dict(clip, mode="candidate")], make_highlights=False)


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="Optional offline FFmpeg dependencies missing",
)
def test_encoded_box_is_visible_on_only_requested_frame(tmp_path):
    filters = subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"])
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"])
    if b" ass " not in filters or b" drawtext " not in filters or b" libx264 " not in encoders:
        pytest.skip("Need libass, drawtext and x264 for Phase 1 rendering")
    src = tmp_path / "source.mp4"
    dest = tmp_path / "rendered.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=1920x1080:r=30",
            "-frames:v",
            "5",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-output_ts_offset",
            "0.066",
            str(src),
        ],
        check=True,
    )
    verify_video(src, 5, 30)
    digest = sha256(src)
    overlay = Overlay(5, 30, "快速目标", alerts=False)
    overlay.box(2, 3, (100, 100, 160, 160), "kept")
    overlay.encode(src, dest, digest)
    assert sha256(src) == digest
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(dest),
            "-vf",
            "crop=80:80:90:90",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    assert len(raw) == 5 * 6400
    bright = [max(raw[i : i + 6400]) > 90 for i in range(0, len(raw), 6400)]
    assert bright == [False, False, True, False, False]
    with pytest.raises(ValueError, match="timeline"):
        verify_video(dest, 4, 30, output=True)
