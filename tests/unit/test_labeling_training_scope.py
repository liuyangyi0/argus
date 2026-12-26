"""Active-learning jobs may only claim labels from their own camera and zone."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import insert

from argus.dashboard.routes import labeling
from argus.storage.database import Database
from argus.storage.models import LabelingQueueRecord


@pytest.fixture
def scope(tmp_path, monkeypatch):
    db = Database(database_url=f"sqlite:///{(tmp_path / 'labels.db').as_posix()}")
    db.initialize()
    app = FastAPI()
    app.state.db = db
    app.include_router(labeling.router)
    monkeypatch.setattr(labeling, "require_permission", lambda *_: True)
    monkeypatch.setattr(labeling, "current_username", lambda _: "engineer")
    baseline, validation = Mock(return_value=True), Mock(return_value=True)
    monkeypatch.setattr(labeling, "_copy_to_baselines", baseline)
    if hasattr(labeling, "_copy_to_validation"):
        monkeypatch.setattr(labeling, "_copy_to_validation", validation)
    try:
        with TestClient(app) as client:
            yield client, db, baseline, validation
    finally:
        db.close()


def _labels(db, zone, count, camera="cam_01"):
    ids = []
    for i in range(count):
        record = db.save_labeling_entry(LabelingQueueRecord(
            camera_id=camera, zone_id=zone, frame_number=i,
            frame_path=f"{camera}_{zone}_{i}.jpg", anomaly_score=0.5, entropy=0.8,
        ))
        db.label_entry(record.id, label="normal" if i % 2 == 0 else "anomaly", labeled_by="op")
        ids.append(record.id)
    return ids


@pytest.mark.parametrize("filters", [{}, {"zone_id": "A"}, {"zone_id": "missing"}])
def test_underfilled_or_missing_zone_cannot_borrow_labels(scope, filters):
    client, db, baseline, validation = scope
    _labels(db, "A", 3)
    _labels(db, "B", 2)
    response = client.post("/trigger-retrain", json={"camera_id": "cam_01", **filters})
    assert response.status_code == 400
    assert not db.list_training_jobs()
    baseline.assert_not_called()
    validation.assert_not_called()


def test_explicit_zone_scopes_both_copies_and_job_lineage(scope):
    client, db, baseline, validation = scope
    other = _labels(db, "B", 6)
    wanted = _labels(db, "A", 5)
    response = client.post("/trigger-retrain", json={"camera_id": "cam_01", "zone_id": "A"})
    assert response.status_code == 200
    data = response.json()["data"]
    assert (data["normal_count"], data["anomaly_count"]) == (3, 2)
    assert [c.args[1] for c in baseline.call_args_list] == [f"cam_01_A_{i}.jpg" for i in (0, 2, 4)]
    if hasattr(labeling, "_copy_to_validation"):
        assert [c.args[1] for c in validation.call_args_list] == [f"cam_01_A_{i}.jpg" for i in (1, 3)]
    job = db.get_training_job(data["job_id"])
    assert (job.camera_id, job.zone_id) == ("cam_01", "A")
    ids = json.loads(job.hyperparameters)["labeling_entry_ids"]
    assert ids == wanted
    db.mark_labeling_trained(ids, trained_into="model-v1")
    assert [e.id for e in db.get_labeled_entries(trained_into="")] == other


@pytest.mark.parametrize("filters", [{}, {"camera_id": "cam_01"}, {"zone_id": "A"}])
def test_unspecified_scope_selects_one_eligible_camera_zone(scope, filters):
    client, db, _, _ = scope
    _labels(db, "A", 4, camera="cam_02")
    _labels(db, "B", 4, camera="cam_02")
    _labels(db, "B", 2)
    wanted = _labels(db, "A", 5)
    response = client.post("/trigger-retrain", json=filters)
    assert response.status_code == 200
    job = db.get_training_job(response.json()["data"]["job_id"])
    assert (job.camera_id, job.zone_id) == ("cam_01", "A")
    assert json.loads(job.hyperparameters)["labeling_entry_ids"] == wanted


@pytest.mark.parametrize("zone", ["default", "", None])
def test_explicit_default_zone_includes_legacy_empty_zone_only(scope, zone):
    client, db, _, _ = scope
    _labels(db, "A", 6)
    wanted = _labels(db, "default", 3) + _labels(db, "", 2)
    response = client.post("/trigger-retrain", json={"camera_id": "cam_01", "zone_id": zone})
    assert response.status_code == 200
    job = db.get_training_job(response.json()["data"]["job_id"])
    assert job.zone_id == "default"
    assert json.loads(job.hyperparameters)["labeling_entry_ids"] == wanted


def test_scope_is_selected_before_the_500_entry_training_limit(scope):
    client, db, baseline, _ = scope
    start = datetime(2025, 1, 1)
    with db.get_session() as session:
        session.execute(insert(LabelingQueueRecord), [
            {
                "camera_id": "cam_01", "zone_id": "A" if i < 500 else "B",
                "frame_number": i, "frame_path": f"{i}.jpg",
                "anomaly_score": 0.5, "entropy": 0.8,
                "label": "normal", "status": "labeled",
                "labeled_at": start + timedelta(seconds=i),
            }
            for i in range(1005)
        ])
        session.commit()
    assert {e.zone_id for e in db.get_labeled_entries(trained_into="")} == {"A"}

    def submit(filters):
        response = client.post("/trigger-retrain", json=filters)
        assert response.status_code == 200
        job = db.get_training_job(response.json()["data"]["job_id"])
        assert (job.camera_id, job.zone_id) == ("cam_01", "B")
        return json.loads(job.hyperparameters)["labeling_entry_ids"]

    # B is entirely behind the first page but is the larger eligible group.
    batch = submit({"camera_id": "cam_01", "zone_id": "B"})
    assert len(batch) == 500
    assert [c.args[1] for c in baseline.call_args_list] == [f"{i}.jpg" for i in range(500, 1000)]
    assert submit({}) == batch
    db.mark_labeling_trained(batch, trained_into="model-v1")
    tail = submit({"camera_id": "cam_01", "zone_id": "B"})
    assert len(tail) == 5
    assert set(tail).isdisjoint(batch)
    db.mark_labeling_trained(tail, trained_into="model-v2")
    response = client.post("/trigger-retrain", json={"camera_id": "cam_01", "zone_id": "B"})
    assert response.status_code == 400
    assert len(db.get_labeled_entries(trained_into="")) == 500
