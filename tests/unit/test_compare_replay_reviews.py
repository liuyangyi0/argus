from __future__ import annotations

import json
from copy import deepcopy

import pytest

from scripts.compare_replay_reviews import compare, main


def _clip(key, counts, *cases):
    return dict(
        id=key,
        clip_id=f"source_{key}",
        mode="candidate",
        source_sha256="a" * 64,
        frames=400,
        fps=10,
        cases=list(cases),
        counts=counts,
    )


@pytest.fixture
def pair(tmp_path):
    before = tmp_path / "old"
    after = tmp_path / "new"
    before.mkdir()
    after.mkdir()
    data = dict(
        mode="candidate",
        clips=[
            _clip(
                "fast",
                {
                    "fast": dict(
                        passes=2, path_hits=1, high_hits=1, high=2, windows=1, window_hits=1
                    )
                },
                dict(id="F1", start=2, at=2.5, end=3, status="hit"),
                dict(id="F2", start=3, at=3.6, end=4, status="miss"),
            ),
            _clip(
                "static",
                {
                    "static": dict(
                        window_samples=10, combined_hits=6, kept_hits=3, combined_windows=1
                    )
                },
                dict(id="S1", start=5, at=6, end=7, status="partial"),
            ),
            _clip(
                "normal",
                {
                    "fast": dict(path_frames=3, excluded=50),
                    "static": dict(raw=30, kept=19, combined=19, extra=0, samples=40),
                },
            ),
        ],
    )
    (before / "review.json").write_text(json.dumps(data))
    return before, after, data


def test_compare_ignores_case_order_and_suspect_changes_and_uses_original_focus(pair):
    before, after, data = pair
    fast, static, normal = data["clips"]
    fast["cases"][1].update(at=3.8, status="hit")
    fast["cases"].reverse()
    fast["counts"]["fast"].update(path_hits=2, high_hits=2)
    static["counts"]["static"]["combined_hits"] = 9
    static["cases"][0].update(at=5.1, status="hit")
    normal["counts"]["static"].update(after_background=14, weak_samples=6, kept=10, combined=10)
    normal["cases"].append(dict(id="N-S01", start=5, at=6.5, end=8, status="suspect"))
    data["clips"].reverse()
    (after / "review.json").write_text(json.dumps(data))
    assert compare(before, after) == []
    report = (after / "comparison.md").read_text(encoding="utf-8")
    assert "1 / 2 | 2 / 2 | +1" in report
    assert "6 / 10 | 9 / 10 | +3" in report
    assert "19 / 40 | 14 / 40 | -5" in report
    assert "未分流 | 6 / 40" in report
    assert "00:03.600" in report and "00:06.000" in report and "00:06.500" in report
    assert "未发现指标退步" in report


def test_regression_flag_reports_losses_even_with_unchanged_pass_count(pair):
    before, after, data = pair
    fast, static, normal = data["clips"]
    fast["cases"][0]["status"], fast["cases"][1]["status"] = "miss", "hit"
    static["counts"]["static"]["combined_hits"] = 5
    normal["counts"]["fast"]["path_frames"] += 1
    (after / "review.json").write_text(json.dumps(data))
    args = ["--before", str(before), "--after", str(after)]
    assert main(args) == 0
    assert main([*args, "--fail-on-regression"]) == 1
    report = (after / "comparison.md").read_text(encoding="utf-8")
    assert "F1 匹配 → 未匹配" in report
    assert "位置匹配采样从 6 变为 5" in report
    assert "快速轨迹候选帧从 3 变为 4" in report


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d.update(mode="alerts"),
        lambda d: d["clips"].pop(),
        lambda d: d["clips"][1].update(mode="alerts"),
        lambda d: d["clips"][0].update(source_sha256="c" * 64),
        lambda d: d["clips"][0].update(annotation_sha256="d" * 64),
        lambda d: d["clips"][1].update(frames=405),
        lambda d: d["clips"][2].update(fps=9),
        lambda d: d["clips"][0]["cases"][0].update(start=2.2),
        lambda d: d["clips"][0]["cases"][0].update(id="F3"),
        lambda d: d["clips"][0]["cases"][0].update(id="F2"),
        lambda d: d["clips"][1]["counts"]["static"].update(window_samples=11),
        lambda d: d["clips"][2]["counts"]["static"].update(kept=-1),
    ],
)
def test_mismatched_inputs_do_not_publish_a_comparison(pair, edit):
    before, after, data = pair
    modified = deepcopy(data)
    edit(modified)
    (after / "review.json").write_text(json.dumps(modified))
    with pytest.raises(ValueError):
        compare(before, after)
    assert not (after / "comparison.md").exists()
