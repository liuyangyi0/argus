"""Camera calibration management API routes."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import structlog
from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse

from argus.dashboard._security import has_symlink_between, is_link_or_reparse
from argus.dashboard.api_response import (
    api_forbidden,
    api_not_found,
    api_success,
    api_validation_error,
)
from argus.dashboard.auth import require_permission

logger = structlog.get_logger()
router = APIRouter()

_VALID_CAMERA_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_MAX_CALIBRATION_UPLOAD_BYTES = 2 * 1024 * 1024


def _calibration_dir(request: Request) -> Path:
    """Get calibration directory from app config."""
    config = getattr(request.app.state, "config", None)
    if config and hasattr(config, "physics"):
        return Path(config.physics.calibration_dir)
    return Path("data/calibration")


def _resolve_camera_cal_dir(request: Request, camera_id: str) -> Path | None:
    """Validate camera_id and resolve its calibration directory strictly inside root."""
    if not isinstance(camera_id, str) or not _VALID_CAMERA_ID_RE.fullmatch(camera_id):
        return None
    root = _calibration_dir(request).resolve()
    candidate = root / camera_id
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        return None
    if not resolved.is_relative_to(root) or resolved == root:
        return None
    if has_symlink_between(candidate, root):
        return None
    return resolved


def _safe_cal_child(cal_dir: Path, root: Path, child_name: str) -> Path | None:
    """Resolve a direct child of *cal_dir* rejecting symlinks/reparse points and escapes."""
    child = cal_dir / child_name
    try:
        resolved_root = root.resolve()
        if has_symlink_between(child, resolved_root):
            return None
        if child.exists() and is_link_or_reparse(child):
            return None
        resolved_child = child.resolve(strict=False)
        if not resolved_child.is_relative_to(resolved_root):
            return None
    except OSError:
        return None
    return child


@router.get("/{camera_id}")
def get_calibration_status(request: Request, camera_id: str) -> JSONResponse:
    """Get calibration status for a camera."""
    if not require_permission(request, "read_cameras"):
        return api_forbidden("权限不足")

    cal_dir = _resolve_camera_cal_dir(request, camera_id)
    if cal_dir is None:
        return api_validation_error("Invalid camera_id")

    cal_file = _safe_cal_child(cal_dir, _calibration_dir(request), "calibration.json")
    if cal_file is None:
        return api_validation_error("Invalid calibration file path")
    if not cal_file.exists():
        return api_success({
            "camera_id": camera_id,
            "calibrated": False,
            "message": "No calibration file found",
        })

    try:
        data = json.loads(cal_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("calibration payload must be a JSON object")
    except (OSError, json.JSONDecodeError, ValueError):
        return api_validation_error("Corrupted calibration file")

    return api_success({
        "camera_id": camera_id,
        "calibrated": True,
        "reprojection_error": data.get("reprojection_error", 0),
        "image_size": data.get("image_size", [0, 0]),
    })


@router.post("/{camera_id}/upload")
async def upload_calibration(
    request: Request,
    camera_id: str,
    file: UploadFile = File(...),
) -> JSONResponse:
    """Upload a pre-computed calibration JSON file."""
    if not require_permission(request, "edit_config"):
        return api_forbidden("权限不足")

    cal_dir = _resolve_camera_cal_dir(request, camera_id)
    if cal_dir is None:
        return api_validation_error("Invalid camera_id")

    if not file.filename or not file.filename.endswith(".json"):
        return api_validation_error("File must be a JSON file")

    content = await file.read(_MAX_CALIBRATION_UPLOAD_BYTES + 1)
    if len(content) > _MAX_CALIBRATION_UPLOAD_BYTES:
        return api_validation_error("Calibration file exceeds 2 MB limit")

    import numpy as np

    try:
        data = json.loads(content)
        if not isinstance(data, dict):
            return api_validation_error("Calibration JSON must be an object")

        for key in ("camera_matrix", "dist_coeffs", "rotation_matrix", "translation_vector"):
            if key not in data:
                return api_validation_error(f"Missing required field: {key}")

        K = np.asarray(data["camera_matrix"], dtype=np.float64)
        R = np.asarray(data["rotation_matrix"], dtype=np.float64)
        t = np.asarray(data["translation_vector"], dtype=np.float64)
        dist_coeffs = np.asarray(data["dist_coeffs"], dtype=np.float64)

        if K.shape != (3, 3):
            return api_validation_error("camera_matrix must be 3x3")
        if R.shape != (3, 3):
            return api_validation_error("rotation_matrix must be 3x3")
        if t.size < 3:
            return api_validation_error("translation_vector must have 3 elements")
        if dist_coeffs.size < 4:
            return api_validation_error("dist_coeffs must have at least 4 elements")
        if not np.all(np.isfinite(K)):
            return api_validation_error("camera_matrix contains NaN/Inf")
        if not np.all(np.isfinite(R)):
            return api_validation_error("rotation_matrix contains NaN/Inf")
        if not np.all(np.isfinite(t)):
            return api_validation_error("translation_vector contains NaN/Inf")
        if not np.all(np.isfinite(dist_coeffs)):
            return api_validation_error("dist_coeffs contains NaN/Inf")
        if abs(float(np.linalg.det(R)) - 1.0) > 0.1:
            return api_validation_error("rotation_matrix is not orthogonal")

        data["camera_id"] = camera_id
    except (json.JSONDecodeError, UnicodeDecodeError):
        return api_validation_error("Invalid JSON content")
    except (ValueError, TypeError, np.linalg.LinAlgError):
        return api_validation_error("Malformed calibration matrices")

    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_file = _safe_cal_child(cal_dir, _calibration_dir(request), "calibration.json")
    if cal_file is None:
        return api_validation_error("Invalid calibration file path")
    await asyncio.to_thread(cal_file.write_text, json.dumps(data, indent=2), "utf-8")

    logger.info("calibration.uploaded", camera_id=camera_id)
    return api_success({
        "camera_id": camera_id,
        "calibrated": True,
    })


@router.post("/{camera_id}/compute")
async def compute_calibration(request: Request, camera_id: str) -> JSONResponse:
    """Compute calibration from captured checkerboard images.

    Expects checkerboard images in data/calibration/{camera_id}/frames/.
    """
    if not require_permission(request, "edit_config"):
        return api_forbidden("权限不足")

    cal_dir = _resolve_camera_cal_dir(request, camera_id)
    if cal_dir is None:
        return api_validation_error("Invalid camera_id")

    cal_root = _calibration_dir(request)
    frames_dir = _safe_cal_child(cal_dir, cal_root, "frames")
    if frames_dir is None:
        return api_validation_error("Invalid calibration frames path")

    if not frames_dir.exists():
        return api_not_found("No calibration frames directory found")

    cal_out = _safe_cal_child(cal_dir, cal_root, "calibration.json")
    if cal_out is None:
        return api_validation_error("Invalid calibration file path")

    resolved_frames_root = frames_dir.resolve()
    raw_frame_files = sorted(frames_dir.glob("*.jpg")) + sorted(frames_dir.glob("*.png"))
    frame_files: list[Path] = []
    for fp in raw_frame_files:
        try:
            if is_link_or_reparse(fp):
                continue
            if not fp.resolve().is_relative_to(resolved_frames_root):
                continue
        except OSError:
            continue
        frame_files.append(fp)
    if len(frame_files) < 5:
        return api_validation_error(f"Need ≥5 checkerboard frames, found {len(frame_files)}")

    def _run_calibration():
        import cv2
        from argus.physics.calibration import CalibrationTool

        tool = CalibrationTool(camera_id=camera_id)
        added = 0
        for fp in frame_files:
            frame = cv2.imread(str(fp))
            if frame is not None and tool.add_frame(frame):
                added += 1

        if added < 5:
            return None, f"Only {added} frames had detectable corners (need ≥5)"

        data = tool.calibrate()
        tool.save(data, cal_out)
        return data.to_dict(), None

    result, error = await asyncio.to_thread(_run_calibration)
    if error:
        return api_validation_error(error)

    return api_success({
        "camera_id": camera_id,
        "calibrated": True,
        "reprojection_error": result.get("reprojection_error", 0),
        "frames_used": len(frame_files),
    })


@router.get("/{camera_id}/verify")
def verify_calibration(request: Request, camera_id: str) -> JSONResponse:
    """Verify calibration by projecting known world points to pixels.

    Returns a grid of world→pixel mappings for overlay on live feed.
    """
    if not require_permission(request, "read_cameras"):
        return api_forbidden("权限不足")

    cal_dir = _resolve_camera_cal_dir(request, camera_id)
    if cal_dir is None:
        return api_validation_error("Invalid camera_id")

    cal_file = _safe_cal_child(cal_dir, _calibration_dir(request), "calibration.json")
    if cal_file is None:
        return api_validation_error("Invalid calibration file path")
    if not cal_file.exists():
        return api_not_found("No calibration file found")

    from argus.physics.calibration import CameraCalibration

    config = getattr(request.app.state, "config", None)
    pool_z = config.physics.pool_surface_z_mm if config and hasattr(config, "physics") else 0.0
    try:
        cal = CameraCalibration.from_file(cal_file, pool_surface_z_mm=pool_z)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return api_validation_error("Invalid calibration file")

    # Generate a verification grid (1m spacing on pool surface)
    grid_points = []
    for x_m in range(-5, 6):
        for y_m in range(-3, 4):
            x_mm = x_m * 1000.0
            y_mm = y_m * 1000.0
            px, py = cal.world_to_pixel(x_mm, y_mm, pool_z)
            grid_points.append({
                "world_x_mm": x_mm,
                "world_y_mm": y_mm,
                "pixel_x": round(px, 1),
                "pixel_y": round(py, 1),
            })

    cam_pos = cal.camera_position_world
    return api_success({
        "camera_id": camera_id,
        "camera_position": {"x_mm": cam_pos.x_mm, "y_mm": cam_pos.y_mm, "z_mm": cam_pos.z_mm},
        "grid_points": grid_points,
        "pool_surface_z_mm": pool_z,
    })
