"""Camera binding and conservative glass containment at source resolution."""

from pathlib import Path

import pytest

from argus.prefilter.glass_regions import GlassRegions


def _map(*polygons):
    data = dict(
        version=1,
        camera_id="demo",
        reference_size=(1920, 1080),
        regions=tuple(dict(id=f"pane_{i}", polygon=tuple(p)) for i, p in enumerate(polygons)),
    )
    return GlassRegions.model_validate(data)


_BOX = ((0.1, 0.1), (0.4, 0.1), (0.4, 0.6), (0.1, 0.6))


@pytest.mark.parametrize("scale", [0.5, 2 / 3, 1, 4 / 3, 2])
def test_specific_views_keep_the_same_panes_and_leave_drawers_and_handles_out(scale):
    for suffix in ("", "_negative", "_fast"):
        path = Path(f"configs/examples/cabinet_glass{suffix}.json")
        regions = GlassRegions.load(path, camera_id="validation_camera_01")
        shape = (round(1080 * scale), round(1920 * scale), 3)

        def pane(x, y):
            box = [v * scale for v in (x, y, x + 8, y + 8)]
            return regions.region_id(box, shape)

        assert len(regions.regions) == 6
        assert [pane(x, 306) for x in (9, 288, 780, 1160, 1590, 1840)] == [
            "A-L",
            "A-R",
            "B-L",
            "B-R",
            "C-L",
            "C-R",
        ]
        assert pane(945, 414) is None  # vertical handle
        assert pane(318, 1006) is None  # drawer
        assert pane(753, 87) is None  # upper door frame
        with pytest.raises(ValueError, match="another camera"):
            GlassRegions.load(path, camera_id="elsewhere")


def test_views_have_different_edges_and_common_map_is_conservative():
    def contains(suffix):
        regions = GlassRegions.load(Path(f"configs/examples/cabinet_glass{suffix}.json"))
        return regions.contains((179, 190, 189, 200), (1080, 1920))

    assert contains("_fast")
    assert not contains("_negative") and not contains("")


def test_touching_crossing_and_ambiguous_boxes_pass_through():
    other = tuple((x + 0.4, y) for x, y in _BOX)
    regions = _map(_BOX, other[::-1])
    shape = (100, 160 * 100 // 90)  # 16:9 with a truncated width should fail closed for the filter
    assert not regions.contains((20, 20, 45, 40), shape)
    shape = (900, 1600)
    assert regions.contains((161, 100, 511, 400), shape)
    assert regions.region_id((821, 100, 900, 400), shape) == "pane_1"
    assert not regions.contains((160, 100, 511, 400), shape)  # touches the left edge
    assert not regions.contains((161, 100, 700, 400), shape)  # centre inside; right edge outside
    assert not regions.contains((161, 100, 1000, 400), shape)  # spans the two panes
    assert not _map(_BOX, _BOX).contains((161, 100, 511, 400), shape)


def test_trapezoid_only_counts_when_every_corner_is_inside():
    regions = _map(((0.1, 0.1), (0.9, 0.1), (0.75, 0.9), (0.25, 0.9)))
    assert regions.contains([650, 140, 900, 700], (900, 1600, 3))
    assert not regions.contains([320, 140, 900, 700], (900, 1600, 3))


@pytest.mark.parametrize(
    "box",
    [
        None,
        (),
        [300, 200, 400],
        [-1, 200, 440, 210],
        [300, 200, 300, 310],
        [400, 200, 300, 310],
        [300, 200, float("nan"), 310],
        ["300", 200, 400, 310],
        [300, 200, 400, float("inf")],
    ],
)
def test_invalid_box_never_votes_for_filtering(box):
    assert not _map(_BOX).contains(box, (900, 1600, 3))


@pytest.mark.parametrize(
    "poly",
    [
        ((0.0, 0.0), (0.0, 1.0)),  # too few vertices
        ((0.0, 0.0), (1.0, 0.0), (0.2, 0.2), (0.0, 1.0)),  # concave
        ((0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)),  # self-crossing
        ((0.0, 0.0), (0.0, 0.0), (1.0, 1.0)),
        ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0)),
        ((-1.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
        ((0.0, 0.0), (1.0, 0.0), (1.0, float("nan"))),
    ],
)
def test_invalid_polygons_are_rejected_on_load(poly):
    with pytest.raises(ValueError):
        _map(poly)


def test_reject_duplicate_ids():
    data = _map(_BOX).model_dump()
    data["regions"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        GlassRegions.model_validate(data)


@pytest.mark.parametrize("version", [0, True, "1", 1.0, 2])
def test_require_supported_integer_version(version):
    data = _map(_BOX).model_dump()
    data["version"] = version
    with pytest.raises(ValueError):
        GlassRegions.model_validate(data)
