"""Regression tests for the quick-action and workflow disposition flags."""

import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from argus.dashboard.app import create_app
from argus.storage.database import Database
from argus.storage.models import AlertRecord


@pytest.fixture
def db(tmp_path):
    database = Database(database_url=f"sqlite:///{tmp_path / 'alerts.db'}")
    database.initialize()
    try:
        yield database
    finally:
        database.close()


def _check(db, alert_id, status, event_type):
    acknowledged = status in {"acknowledged", "confirmed_anomaly"}
    false_positive = status == "false_positive"
    record = db.get_alert(alert_id)
    assert (record.workflow_status, record.acknowledged, record.false_positive) == (
        status, acknowledged, false_positive,
    )
    latest = [e for e in db.get_pending_outbox_events() if e.resource_id == alert_id][-1]
    payload = json.loads(latest.payload_json)
    assert latest.event_type == payload["type"] == event_type
    assert payload["workflow_status"] == status
    assert payload["acknowledged"] is acknowledged
    assert payload["false_positive"] is false_positive


@pytest.mark.parametrize("bulk", [False, True])
@pytest.mark.parametrize("first", ["acknowledge", "false-positive"])
def test_reclassifying_quick_actions_keeps_alert_and_event_in_sync(db, tmp_path, bulk, first):
    ids = ["first", "second"] if bulk else ["first"]
    for aid in ids:
        db.save_alert(aid, datetime.now(timezone.utc), "cam", "zone", "low", 0.7)
    app = create_app(database=db, alerts_dir=str(tmp_path))
    client = TestClient(app)
    actions = ["acknowledge", "false-positive"]
    if first != actions[0]:
        actions.reverse()
    for action in actions:
        if bulk:
            result = client.post(f"/api/alerts/bulk-{action}", json={"alert_ids": ids})
            assert result.json()["data"]["count"] == len(ids)
        else:
            result = client.post(f"/api/alerts/first/{action}")
            assert result.json()["data"]["alert_id"] == ids[0]
        assert result.status_code == 200
        status = "acknowledged" if action == "acknowledge" else "false_positive"
        for aid in ids:
            _check(db, aid, status, status)


def test_alternating_workflow_and_quick_actions_preserves_notes_and_event_type(db):
    db.save_alert("a", datetime.now(timezone.utc), "cam", "zone", "low", 0.7)
    assert db.update_alert_workflow("a", "confirmed_anomaly", assigned_to="reviewer")
    _check(db, "a", "confirmed_anomaly", "workflow_changed")
    assert db.mark_false_positive("a", notes="reflection")
    _check(db, "a", "false_positive", "false_positive")
    assert db.acknowledge_alert("a", "operator")
    _check(db, "a", "acknowledged", "acknowledged")
    row = db.get_alert("a")
    assert row.notes == "reflection"
    assert row.assigned_to == "reviewer"
    assert row.acknowledged_by == "operator"
    assert db.update_alert_workflow("a", "uncertain")
    _check(db, "a", "uncertain", "workflow_changed")


def test_concurrent_review_clears_flag_even_with_a_stale_initial_read(db, monkeypatch):
    db.save_alert("a", datetime.now(timezone.utc), "cam", "zone", "low", 0.7)
    # Hold a stale identity-map entry to reproduce overlapping reviews without
    # timing-dependent threads or concurrent SQLite writer locks.
    with db.get_session() as stale:
        stale.expire_on_commit = False
        initial = stale.scalar(select(AlertRecord).where(AlertRecord.alert_id == "a"))
        stale.commit()
        assert db.mark_false_positive("a")
        assert not initial.false_positive
        with monkeypatch.context() as patch:
            patch.setattr(db, "get_session", lambda: stale)
            assert db.acknowledge_alert("a", "second-reviewer")
    _check(db, "a", "acknowledged", "acknowledged")
