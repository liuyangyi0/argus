from __future__ import annotations

import json

import pytest

from argus.validation.replay_alerts import load_replay_alerts, summarize_alerts


@pytest.fixture
def replay():
    frames = [
        {
            "frame_index": i,
            "timestamp_sec": i / 30,
            "label": 0,
            "predicted": 0,
            "score_eligible": True,
            "exclusion_reason": None,
            "decision": "tn",
            "scene_guard": {"usable": True, "geometry_normalization_applied": False},
        }
        for i in range(6)
    ]
    frames[0].update(score_eligible=False, exclusion_reason="warmup", decision="excluded")
    frames[1]["candidate_records"] = [{"decision": "candidate", "bbox": [1, 2, 3, 4]}]
    frames[1]["trajectory_shadow"] = {"proposals": [{"bbox": [1, 2, 3, 4]}]}
    frames[2]["scene_guard"].update(usable=False, reason="moved")
    frames[3].update(label=None, decision="unlabeled")
    frames[4].update(
        predicted=1,
        decision="fp",
        alert_id="a",
        detection_type="projectile",
        alert_count=2,
        alert_ids=["a", "b"],
        detection_types=["projectile", "water_leak"],
        alignment_shift_px=[2, -2],
        scene_guard={
            "usable": True,
            "geometry_normalization_applied": True,
            "homography": [[2, 0, 4], [0, 1, 2], [0, 0, 1]],
        },
    )
    frames[5].update(label=1, decision="fn")
    base = {
        "camera_id": "cam",
        "frame_number": 4,
        "timestamp_sec": 4 / 30,
        "score_eligible": True,
        "exclusion_reason": None,
    }
    return {
        "schema_version": "argus.pipeline-video-eval.v1",
        "evaluation_mode": "pipeline",
        "evaluation_origin": "fresh",
        "source_video_sha256": "a" * 64,
        "camera_id": "cam",
        "model_version_id": "v1",
        "model_identity": {"runtime_model_version_id": "v1"},
        "source_artifacts_stable": True,
        "source_fps_available": True,
        "source_total_frames_known": True,
        "source_exhausted": True,
        "truncated_by_max_frames": False,
        "source_read_error": False,
        "sample_every": 1,
        "fps": 30,
        "reported_fps": 30,
        "effective_eval_fps": 30,
        "total_frames": 7,
        "source_total_frames": 7,
        "expected_processed_frames": 7,
        "processed_frames": 6,
        "annotations": {"positive_ranges": [{"start_frame": 5, "end_frame": 5}]},
        "frames": frames,
        "failed_frames": [{"frame_index": 6, "error": "stage failed"}],
        "alerts": [
            dict(
                base,
                alert_id="a",
                detection_type="projectile",
                zone_id="front",
                evidence_json={"features": {"incident_key": "fly-1"}},
                detected_objects=[{"bbox": [6, 7, 18, 12], "track_id": 21}],
            ),
            dict(
                base,
                alert_id="b",
                detection_type="water_leak",
                zone_id="back",
                detected_objects=[{"bbox": [0, 0, 6, 8]}],
            ),
        ],
    }


def _load(tmp_path, replay):
    path = tmp_path / "clip.json"
    path.write_text(json.dumps(replay), encoding="utf-8")
    return load_replay_alerts(
        path,
        source_sha256="a" * 64,
        total_frames=7,
        fps=30.0,
        width=20,
        height=14,
        camera_id="cam",
    )


def test_full_replay_keeps_frame_status_without_promoting_candidates(tmp_path, replay):
    replay["frames"].reverse()
    result = _load(tmp_path, replay)
    assert result["camera_id"] == "cam"
    assert (
        result["model_version_id"] == "v1" and result["model_identity"] == replay["model_identity"]
    )
    frames = result["frames"]
    assert [f["frame_index"] for f in frames] == list(range(7))
    assert [f["state"] for f in frames] == [
        "excluded",
        "scored",
        "scene_blocked",
        "unlabeled",
        "scored",
        "scored",
        "failed",
    ]
    assert [f["decision"] for f in frames] == [
        "excluded",
        "tn",
        "tn",
        "unlabeled",
        "fp",
        "fn",
        "failed",
    ]
    assert frames[0]["reason"] == "warmup" and not frames[0]["score_eligible"]
    assert frames[2]["reason"] == "moved" and frames[2]["score_eligible"]
    assert frames[6]["reason"] == "stage failed" and not frames[6]["score_eligible"]
    assert [i for i, frame in enumerate(frames) if frame["alerts"]] == [4]


def test_match_alert_ids_and_types_before_inverse_alignment_and_warp(tmp_path, replay):
    replay["alerts"].reverse()
    a, b = _load(tmp_path, replay)["frames"][4]["alerts"]
    assert (a["alert_id"], a["detection_type"], a["zone_id"]) == ("a", "projectile", "front")
    assert (a["incident_key"], a["track_id"]) == ("fly-1", 21)
    assert a["boxes"] == [[2, 3, 8, 8]] and a["geometry_state"] == "verified"
    assert b["detection_type"] == "water_leak" and b["boxes"] == [[0, 0, 2, 4]]


@pytest.mark.parametrize("matrix", [None, [[1, 0, 0]] * 3, [[1, 0, 0], [0, 1, 0], [1, 0, -5]]])
def test_unverified_warp_keeps_alert_but_never_guesses_location(tmp_path, replay, matrix):
    replay["frames"][4]["scene_guard"]["homography"] = matrix
    a, b = _load(tmp_path, replay)["frames"][4]["alerts"]
    for alert in (a, b):
        assert alert["geometry_state"] == "unverified_geometry" and not alert["boxes"]


def test_missing_and_invalid_boxes_never_borrow_another_alerts_geometry(tmp_path, replay):
    replay["frames"][4]["scene_guard"]["geometry_normalization_applied"] = False
    replay["alerts"][0]["detected_objects"] = []
    replay["alerts"][1]["detected_objects"].append({"bbox": [0, 0, True, 8]})
    a, b = _load(tmp_path, replay)["frames"][4]["alerts"]
    assert a["geometry_state"] == "missing" and not a["boxes"]
    assert b["geometry_state"] == "partial" and b["boxes"] == [[2, 0, 8, 6]]


@pytest.mark.parametrize(
    "field, bad",
    [
        ("schema_version", "summary"),
        ("evaluation_mode", "detector"),
        ("evaluation_origin", "cached"),
        ("source_video_sha256", "b" * 64),
        ("source_artifacts_stable", False),
        ("camera_id", "other"),
        ("source_fps_available", False),
        ("fps", 29.97),
        ("reported_fps", 25),
        ("effective_eval_fps", 15),
        ("sample_every", 2),
        ("sample_every", True),
        ("source_total_frames_known", False),
        ("total_frames", 6),
        ("source_total_frames", 8),
        ("expected_processed_frames", 6),
        ("processed_frames", 7),
        ("failed_frames", []),
        ("source_exhausted", False),
        ("truncated_by_max_frames", True),
        ("source_read_error", True),
    ],
)
def test_reject_wrong_incomplete_or_sampled_replay(tmp_path, replay, field, bad):
    replay[field] = bad
    with pytest.raises(ValueError):
        _load(tmp_path, replay)


@pytest.mark.parametrize(
    "section, index, changes",
    [
        ("frames", 1, {"frame_index": 0}),
        ("frames", 1, {"frame_index": True}),
        ("frames", 1, {"predicted": 1, "decision": "fp"}),
        ("frames", 1, {"decision": "fn"}),
        ("frames", 4, {"timestamp_sec": 1.0}),
        ("frames", 4, {"alert_ids": ["a", "a"]}),
        ("failed_frames", 0, {"frame_index": 4}),
        ("alerts", 0, {"frame_number": 3}),
        ("alerts", 0, {"detection_type": "water_leak"}),
        ("alerts", 0, {"camera_id": "other"}),
        ("alerts", 0, {"alert_id": "b"}),
        ("alerts", 0, {"score_eligible": False}),
    ],
)
def test_reject_contradictory_records(tmp_path, replay, section, index, changes):
    replay[section][index].update(changes)
    with pytest.raises(ValueError):
        _load(tmp_path, replay)


def test_reject_unlinked_final_alert(tmp_path, replay):
    replay["alerts"].append(dict(replay["alerts"][0], alert_id="extra"))
    with pytest.raises(ValueError, match="Unlinked"):
        _load(tmp_path, replay)


def _review(tmp_path, replay):
    boxes, captions = [], []
    summary = summarize_alerts(
        _load(tmp_path, replay),
        fps=30,
        add_box=lambda *args: boxes.append(args),
        add_caption=lambda *args: captions.append(args),
    )
    return summary, boxes, captions


def test_review_overlays_only_emitted_boxes_and_preserves_frame_denominators(tmp_path, replay):
    result, boxes, captions = _review(tmp_path, replay)
    assert boxes == [(4, 5, [2, 3, 8, 8], "kept"), (4, 5, [0, 0, 2, 4], "kept")]
    assert all(len(text) <= 30 for _, _, text in captions)
    assert (2, 3, "场景阻断") in captions and (6, 7, "处理失败") in captions
    assert [c["status"] for c in result["cases"]] == ["unknown", "suspect", "miss", "unknown"]
    miss = result["cases"][2]
    assert miss["start"] == miss["at"] == 5 / 30 and miss["end"] == 6 / 30
    assert result["counts"]["false_positive_frames"] == 1
    assert result["counts"]["alert_frames"] == 1
    assert result["counts"]["final_alerts"] == 2
    assert result["counts"]["localized_alerts"] == 2


@pytest.mark.parametrize(
    "status, expected",
    [
        ("matched", "hit"),
        ("wrong_type", "partial"),
        ("wrong_location", "partial"),
        ("missing_ground_truth", "partial"),
    ],
)
def test_single_alert_inside_positive_window_prevents_spurious_miss(
    tmp_path, replay, status, expected
):
    replay["frames"][4].update(label=1, decision="tp")
    span = {"start_frame": 4, "end_frame": 5, "name": "物品"}
    replay["annotations"]["positive_ranges"] = [span]
    replay["spatial_review"] = {
        "events": [
            dict(span, status=status, frame_index=4, alert_id="a"),
        ]
    }
    result, _, _ = _review(tmp_path, replay)
    assert [c["status"] for c in result["cases"]] == ["unknown", expected, "unknown"]
    assert result["counts"]["false_positive_frames"] == 0


def test_blocked_or_failed_positive_windows_are_not_misses(tmp_path, replay):
    replay["annotations"]["positive_ranges"] = [
        {"start_frame": 2, "end_frame": 2},
        {"start_frame": 5, "end_frame": 6},
    ]
    replay["frames"][4].update(score_eligible=False, decision="excluded", exclusion_reason="warmup")
    for alert in replay["alerts"]:
        alert.update(score_eligible=False, exclusion_reason="warmup", detected_objects=[])
    result, boxes, captions = _review(tmp_path, replay)
    assert not boxes and any("定位框不全" in text for _, _, text in captions)
    assert {c["status"] for c in result["cases"]} == {"unknown"}
    assert result["counts"]["final_alerts"] == 2
    assert result["counts"]["false_positive_frames"] == 0
