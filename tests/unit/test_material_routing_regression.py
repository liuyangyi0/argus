"""Control frames belong only in the offline evaluation, not the detector."""

import json

import numpy as np
import pytest

from argus.alerts.projectile_incidents import ProjectileIncidents
from argus.prefilter.material_mask import MaterialGlassMask
from scripts.check_material_routing_regression import (
    FIXTURE,
    _alerts,
    _check_grouped_lane,
    _check_ledger,
    check_window,
)


@pytest.fixture
def control():
    fixture = json.loads(FIXTURE.read_bytes())
    expected = [
        (p["frame"], dict(type="projectile", id=f"case-{i}", boxes=[p["box"]]))
        for i, p in enumerate(fixture["targets"])
    ]
    common = [(22000, dict(type="anomaly", id="protected", boxes=[]))]
    return expected + common, common, fixture


def test_frozen_control_interval(control):
    assert check_window(*control) == 16


@pytest.mark.parametrize("change", ["moved", "missing", "retained", "new", "removed", "duplicate"])
def test_regression_cannot_be_hidden_by_totals(control, change):
    before, after, fixture = control
    if change == "moved":
        before[0] = (before[0][0] + 1, before[0][1])
    if change == "missing":
        before.pop(0)
    if change == "retained":
        after.append(before[0])
    if change == "new":
        after.append((22500, dict(type="projectile", id="new", boxes=[[0, 1, 2, 3]])))
    if change == "removed":
        after.clear()
    if change == "duplicate":
        after.append(after[0])
    with pytest.raises(ValueError):
        check_window(before, after, fixture)


@pytest.fixture
def routed():
    mask = np.ones((32, 32), dtype=bool)
    router = MaterialGlassMask("check", mask, coarse_mask=mask)
    alert = dict(id="a", type="persistent_change", boxes=[[6, 7, 12, 16]])
    decision = dict(
        routes=router.route_alert(alert, mask.shape),
        baseline_keep=False,
        keep=False,
        reason="returned_background",
    )
    return dict(i=1, alert=alert, **decision), [(1, alert)], (mask, mask)


def test_both_lanes_rejecting_an_alert_still_requires_its_decision(tmp_path, routed):
    row, inputs, masks = routed
    path = tmp_path / "input.jsonl"
    empty = dict(i=0, alerts=[])
    event = dict(i=1, alerts=[row["alert"]])
    path.write_text("\n".join(map(json.dumps, [empty, event])), encoding="utf8")
    raw = _alerts(path, range(2))
    assert raw == inputs
    _check_ledger([row], raw, masks)
    with pytest.raises(ValueError, match="raw alert"):
        _check_ledger([], raw, masks)
    with pytest.raises(ValueError, match="raw alert"):
        _check_ledger([row, row], raw, masks)
    with pytest.raises(ValueError, match="raw alert"):
        _check_ledger([dict(row, alert=dict(row["alert"], id="other"))], raw, masks)
    path.write_text(json.dumps(event), encoding="utf8")
    with pytest.raises(ValueError, match="unexpected frame"):
        _alerts(path, range(2))


@pytest.mark.parametrize("change", ["legacy", "wrong_mask", "nested", "kept"])
def test_static_routes_must_agree_with_masks_and_nested_record(routed, change):
    row, inputs, masks = routed
    decision = {k: row[k] for k in ("routes", "keep", "baseline_keep", "reason")}
    record = dict(
        i=row["i"],
        alert=row["alert"],
        decision=decision,
        routes=row["routes"],
        kept=False,
        baseline=False,
    )
    _check_ledger([record], inputs, masks, static=True)
    if change == "legacy":
        del record["routes"]
        del decision["routes"]
    elif change == "wrong_mask":
        masks = tuple(np.zeros_like(m) for m in masks)
    elif change == "nested":
        decision["routes"] = []
    else:
        record["kept"] = True
    with pytest.raises(ValueError):
        _check_ledger([record], inputs, masks, static=True)


def test_grouped_lane_catches_filtered_vs_after_mismatch(tmp_path):
    """before/after grouped streams must match ProjectileIncidents on baseline/filtered."""
    meta = dict(sha256="abc123", config="cfg123")
    for lane in ("baseline", "filtered", "before", "after"):
        (tmp_path / lane).mkdir()

    base_meta = dict(
        source=meta["sha256"],
        config_sha256=meta["config"],
        processed_size=[640, 480],
        material_routing=False,
    )
    (tmp_path / "baseline" / "negfast.json").write_text(
        json.dumps(base_meta), encoding="utf8"
    )
    (tmp_path / "filtered" / "negfast.json").write_text(
        json.dumps(dict(base_meta, material_routing=True)), encoding="utf8"
    )
    (tmp_path / "before" / "negfast.json").write_text(
        json.dumps(dict(base_meta, merge_projectiles=True, material_routing=False)),
        encoding="utf8",
    )
    (tmp_path / "after" / "negfast.json").write_text(
        json.dumps(dict(base_meta, merge_projectiles=True, material_routing=True)),
        encoding="utf8",
    )

    alert_0 = dict(id="p-0", type="projectile", boxes=[[10, 10, 30, 30]], frame_number=0)
    alert_1 = dict(id="p-1", type="projectile", boxes=[[12, 12, 32, 32]], frame_number=1)
    baseline_rows = [dict(i=0, alerts=[alert_0]), dict(i=1, alerts=[alert_1])]
    filtered_rows = [dict(i=0, alerts=[]), dict(i=1, alerts=[alert_1])]

    (tmp_path / "baseline" / "negfast-new.jsonl").write_text(
        "\n".join(map(json.dumps, baseline_rows)), encoding="utf8"
    )
    (tmp_path / "filtered" / "negfast-new.jsonl").write_text(
        "\n".join(map(json.dumps, filtered_rows)), encoding="utf8"
    )

    def _write_grouped(src_rows, dest_path):
        merger = ProjectileIncidents()
        out = []
        for row in src_rows:
            kept, links = merger.group(
                row["alerts"], frame=row["i"], timestamp=row["i"] / 30.0, shape=(480, 640)
            )
            out.append(dict(i=row["i"], alerts=kept, links=links))
        dest_path.write_text("\n".join(map(json.dumps, out)), encoding="utf8")

    _write_grouped(baseline_rows, tmp_path / "before" / "negfast-new.jsonl")
    _write_grouped(filtered_rows, tmp_path / "after" / "negfast-new.jsonl")

    # Matching baseline->before and filtered->after must pass
    _check_grouped_lane(tmp_path, "negfast", "baseline", "before", meta, range(2), normal=True)
    _check_grouped_lane(tmp_path, "negfast", "filtered", "after", meta, range(2), normal=True)

    # Tamper with after/ so an alert still present in filtered/ disappears
    tampered_after = [dict(i=0, alerts=[], links=[]), dict(i=1, alerts=[], links=[])]
    (tmp_path / "after" / "negfast-new.jsonl").write_text(
        "\n".join(map(json.dumps, tampered_after)), encoding="utf8"
    )
    with pytest.raises(ValueError, match="grouped alerts mismatch"):
        _check_grouped_lane(tmp_path, "negfast", "filtered", "after", meta, range(2), normal=True)
