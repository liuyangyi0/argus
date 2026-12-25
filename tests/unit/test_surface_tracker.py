"""Surface previews belong to a camera, a source session and a frame size."""

from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from argus.capture import surface_tracker
from argus.capture.camera import FrameData
from argus.capture.manager import CameraManager
from argus.capture.surface_tracker import SurfaceTracker
from argus.config.schema import AlertConfig, CameraConfig
from argus.core.frame_identity import build_frame_identity
from argus.dashboard.routes.cameras import router

CAMERA = "cabinet"
TOKEN = ("first", 1)
SIZE = (320, 180)
QUAD = np.array([[0.25, 0.25], [0.5, 0.25], [0.5, 0.75], [0.25, 0.75]], np.float32)


def _frame(token=TOKEN, size=SIZE, camera_id=CAMERA):
    width, height = size
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image.flags.writeable = False
    identity = build_frame_identity(
        camera_id=camera_id,
        source_declared="demo",
        source_runtime="demo",
        stream_id=None,
        frame_index=1,
        source_session_id=token[0],
        source_epoch=token[1],
    )
    return FrameData(image, camera_id, 0.0, 1, size, identity=identity)


def _config(**kwargs):
    return CameraConfig(camera_id=CAMERA, name="Cabinet", source="demo", **kwargs)


@pytest.fixture
def reviewed():
    return {
        "camera_id": CAMERA,
        "version": 1,
        "reference_size": [1920, 1080],
        "regions": [{"id": "left", "polygon": QUAD.tolist()}],
    }


@pytest.fixture
def pending():
    """Control completion order without sleeping or reaching into tracker state."""
    jobs = []
    executor = Mock()

    def submit(fn, frame):
        assert fn is surface_tracker.find_glass_candidates
        assert not jobs or jobs[-1].done(), "only one job per camera may run"
        jobs.append(Future())
        return jobs[-1]

    executor.submit.side_effect = submit
    return SurfaceTracker(CAMERA, executor=executor), jobs


def test_real_async_worker_nonblocking_and_throttled(monkeypatch):
    started, release = Event(), Event()
    workers = []
    detector = surface_tracker.find_glass_candidates
    data = _frame()

    def detect(image):
        workers.append(get_ident())
        started.set()
        assert release.wait(timeout=5)
        return detector(image)

    monkeypatch.setattr(surface_tracker, "find_glass_candidates", detect)
    with ThreadPoolExecutor(max_workers=1) as executor:
        tracker = SurfaceTracker(CAMERA, executor=executor)
        try:
            tracker.observe(data, now=0.0)
            assert started.wait(timeout=5)
            assert workers[0] != get_ident()
            tracker.observe(data, now=1.0)  # still busy, no queued duplicate
            assert tracker.snapshot(TOKEN)["state"] == "collecting"
        finally:
            release.set()
        # A single-worker barrier also waits for the previous done callback.
        executor.submit(lambda: None).result(timeout=5)
        assert len(workers) == 1
        for now in (1.1, 1.2, 1.7):
            tracker.observe(data, now=now)
            executor.submit(lambda: None).result(timeout=5)
        assert len(workers) == 3
        assert tracker.snapshot(TOKEN)["state"] == "empty"
        assert not data.frame.flags.writeable and not data.frame.any()


def test_candidate_requires_consensus_and_clears_on_error(pending):
    tracker, jobs = pending
    data = _frame()
    for now, sample in enumerate(([QUAD], [], [QUAD])):
        tracker.observe(data, now=now)
        assert tracker.snapshot(TOKEN)["regions"] == []
        jobs[-1].set_result(sample)

    status = tracker.snapshot(TOKEN)
    assert status == {
        "camera_id": CAMERA,
        "state": "candidate",
        "reference_size": list(SIZE),
        "regions": [{"id": "glass-1", "material": "glass", "polygon": QUAD.tolist()}],
    }
    for token in (None, ("first", 2), ("other", 1)):
        assert tracker.snapshot(token) == {
            "camera_id": CAMERA,
            "state": "collecting",
            "reference_size": None,
            "regions": [],
        }

    tracker.observe(data, now=3)
    assert len(jobs) == 3
    tracker.observe(data, now=17)
    jobs[-1].set_exception(RuntimeError("detector failed"))
    assert tracker.snapshot(TOKEN)["state"] == "unavailable"
    assert tracker.snapshot(TOKEN)["regions"] == []
    for now in (32, 33, 34):
        tracker.observe(data, now=now)
        jobs[-1].set_result([])
    assert tracker.snapshot(TOKEN)["state"] == "empty"


def test_occlusion_is_only_carried_for_one_refresh_in_the_same_view(pending):
    tracker, jobs = pending
    data = _frame()
    panel = np.array([[0.1, 0.2], [0.2, 0.2], [0.2, 0.7], [0.1, 0.7]], np.float32)
    panes = [panel + np.array([dx, 0], np.float32) for dx in (0, 0.3, 0.6)]

    def refresh(t, quads):
        for dt in (0, 0.5, 1):
            tracker.observe(data, now=t + dt)
            jobs[-1].set_result(quads)
        return tracker.snapshot(TOKEN)["regions"]

    assert len(refresh(0, panes)) == 3
    partial = refresh(16, panes[1:])
    assert len(partial) == 3 and partial[-1]["carried"]
    assert len(refresh(32, panes[1:])) == 2
    assert len(refresh(48, panes)) == 3
    assert len(refresh(64, [q + 0.025 for q in panes[:2]])) == 2
    assert len(refresh(80, panes)) == 3
    assert len(refresh(120, panes[:2])) == 2


def test_resolution_change_immediately_hides_published_candidate(pending):
    tracker, jobs = pending
    for now in (0, 1, 2):
        tracker.observe(_frame(), now=now)
        jobs[-1].set_result([QUAD])
    assert tracker.snapshot(TOKEN)["state"] == "candidate"

    # The 15 s periodic rescan interval must not delay rebuilding a changed view.
    tracker.observe(_frame(size=(640, 480)), now=2.1)
    assert len(jobs) == 4
    assert tracker.snapshot(TOKEN) == {
        "camera_id": CAMERA,
        "state": "collecting",
        "reference_size": [640, 480],
        "regions": [],
    }
    jobs[-1].set_result([])


@pytest.mark.parametrize(
    ("token", "size"),
    [
        (("second", 1), SIZE),
        (("first", 2), SIZE),
        (TOKEN, (640, 360)),
    ],
)
def test_late_result_from_previous_view_cannot_vote(pending, token, size):
    tracker, jobs = pending
    original, new = _frame(), _frame(token, size)
    for now in (0, 1):
        tracker.observe(original, now=now)
        jobs[-1].set_result([QUAD])
    tracker.observe(original, now=2)
    late = jobs[-1]
    tracker.observe(new, now=3)
    late.set_result([QUAD])

    for now, batch in enumerate(([QUAD], [], []), start=4):
        assert tracker.snapshot(token) == {
            "camera_id": CAMERA,
            "state": "collecting",
            "reference_size": list(size),
            "regions": [],
        }
        tracker.observe(new, now=now)
        jobs[-1].set_result(batch)
    assert tracker.snapshot(token)["state"] == "empty"


def test_disabled_and_invalid_inputs_never_submit_a_job():
    executor = Mock()
    disabled = SurfaceTracker(CAMERA, enabled=False, executor=executor)
    disabled.observe(_frame())
    assert disabled.snapshot(TOKEN) == {
        "camera_id": CAMERA,
        "state": "disabled",
        "reference_size": None,
        "regions": [],
    }
    tracker = SurfaceTracker(CAMERA, executor=executor)
    unidentified = _frame()
    unidentified.identity = None
    for invalid in (unidentified, _frame(camera_id="other"), _frame(size=(8, 8))):
        tracker.observe(invalid)
    assert tracker.snapshot(TOKEN)["state"] == "collecting"
    executor.submit.assert_not_called()


@pytest.mark.parametrize("automatic", [True, False])
def test_manual_map_has_priority_only_on_matching_views(reviewed, automatic):
    config = _config(auto_glass_regions=automatic, glass_regions=reviewed)
    executor = Mock()
    tracker = SurfaceTracker(
        CAMERA,
        enabled=config.auto_glass_regions,
        confirmed=config.glass_regions,
        executor=executor,
    )
    for size, state in [
        (SIZE, "confirmed"),
        ((320, 240), "unavailable"),
        ((640, 360), "confirmed"),
    ]:
        tracker.observe(_frame(size=size))
        status = tracker.snapshot(TOKEN)
        assert status["reference_size"] == list(size)
        assert status["state"] == state
        expected = [{"material": "glass", **reviewed["regions"][0]}] if state == "confirmed" else []
        assert status["regions"] == expected
    executor.submit.assert_not_called()


def test_camera_config_and_tracker_reject_wrong_camera(reviewed):
    assert _config().auto_glass_regions is True
    with pytest.raises(ValidationError, match="another camera"):
        _config(glass_regions={**reviewed, "camera_id": "other"})
    with pytest.raises(ValueError, match="different camera"):
        SurfaceTracker("other", confirmed=_config(glass_regions=reviewed).glass_regions)


def test_surface_endpoint_returns_only_current_source_geometry(reviewed):
    class _InjectUserASGI:
        def __init__(self, inner):
            self._inner = inner

        async def __call__(self, scope, receive, send):
            if scope["type"] == "http":
                scope.setdefault("state", {})["user"] = {
                    "username": "test-viewer",
                    "role": "viewer",
                }
            await self._inner(scope, receive, send)

    app = FastAPI()
    app.add_middleware(_InjectUserASGI)
    app.include_router(router, prefix="/api/cameras")
    cam_cfg = _config(glass_regions=reviewed)
    manager = CameraManager([cam_cfg], AlertConfig())
    app.state.camera_manager = manager
    tracker = SurfaceTracker(CAMERA, confirmed=cam_cfg.glass_regions)
    tracker.observe(_frame())
    source = SimpleNamespace(source_token=TOKEN, surface_tracker=tracker)
    manager._sources[CAMERA] = source
    path = f"/api/cameras/{CAMERA}/surfaces"
    with TestClient(app) as client:
        result = client.get(path)
        assert result.status_code == 200
        assert result.json()["code"] == 0
        assert result.json()["data"] == tracker.snapshot(TOKEN)
        source.source_token = ("first", 2)
        assert client.get(path).json()["data"]["regions"] == []
        assert client.get("/api/cameras/missing/surfaces").status_code == 404
        app.state.camera_manager = None
        assert client.get(path).status_code == 503


@pytest.mark.parametrize("change", ["source", "token"])
def test_manager_discards_snapshot_if_source_changes_during_read(change):
    manager = CameraManager([], AlertConfig())
    tracker = Mock()
    source = SimpleNamespace(source_token=TOKEN, surface_tracker=tracker)
    manager._sources[CAMERA] = source

    def switched(token):
        assert token == TOKEN
        if change == "source":
            manager._sources.pop(CAMERA)
        else:
            source.source_token = ("first", 2)
        return {"state": "candidate", "regions": [{"id": "stale"}]}

    tracker.snapshot.side_effect = switched
    assert manager.get_surface_status(CAMERA) is None
