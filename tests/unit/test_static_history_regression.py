import json

import pytest

from scripts.check_static_history_regression import BASELINE, check_anchors


@pytest.fixture
def ledger():
    baseline = json.loads(BASELINE.read_bytes())
    rows = []
    for anchor in baseline["anchors"]:
        box = anchor["target"]
        rows.append(
            dict(
                i=anchor["frame"],
                alert=dict(
                    type="persistent_change",
                    id=anchor["id"],
                    boxes=[box],
                    objects=[dict(class_name="static_foreign", bbox=box)],
                ),
                appearance={"keep": True},
                decision={"keep": True},
                kept=True,
            )
        )
    return rows, baseline["source"]


def test_early_hits_do_not_count_towards_static_recall(ledger):
    result = check_anchors(*ledger)
    assert result == dict(
        inside=["S01", "S03", "S06"], early=["S04", "S09", "S10"], lost=[], passed=True
    )


@pytest.mark.parametrize("index", range(6))
def test_every_previous_static_hit_is_required(ledger, index):
    rows, source = ledger
    rows[index]["decision"]["keep"] = False
    result = check_anchors(rows, source)
    assert not result["passed"]
    assert result["lost"] == [rows[index]["alert"]["id"]]


@pytest.mark.parametrize("change", ["time", "geometry", "manual_box", "wrong_kind", "ambiguous"])
def test_unverified_hit_cannot_substitute_for_the_original(ledger, change):
    rows, source = ledger
    first = rows[0]
    if change == "time":
        first["i"] += 1
    elif change == "geometry":
        first["alert"]["boxes"][0][:] = [10, 20, 30, 40]
    elif change == "manual_box":
        first["synthetic"] = True
    elif change == "wrong_kind":
        first["alert"]["type"] = "anomaly"
    else:
        rows.append(first)
    with pytest.raises(ValueError, match="unique measured match"):
        check_anchors(rows, source)


def test_unrelated_footage_rejected(ledger):
    with pytest.raises(ValueError, match="wrong static source"):
        check_anchors(ledger[0], "another clip")
