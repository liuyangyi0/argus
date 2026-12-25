"""Post-capture review: score baseline frames with current model to flag outliers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import structlog

logger = structlog.get_logger()

_CAMERA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_camera_id(camera_id: str) -> str:
    """Reject path traversal or glob metacharacters in camera_id."""
    if (
        not isinstance(camera_id, str)
        or not _CAMERA_ID_RE.fullmatch(camera_id)
        or ".." in camera_id
    ):
        raise ValueError(f"Invalid camera_id: {camera_id!r}")
    return camera_id


def _contained_camera_dir(root: Path, camera_id: str) -> Path | None:
    """Return ``root / camera_id`` only if it exists and stays within ``root``."""
    resolved_root = root.resolve()
    candidate = (resolved_root / camera_id).resolve()
    if not candidate.is_dir() or candidate.parent != resolved_root:
        return None
    return candidate


def post_capture_review(
    version_dir: Path,
    camera_id: str,
    models_dir: Path,
    exports_dir: Path,
    flag_percentile: float = 0.99,
    progress_callback: Callable[[int, str], None] | None = None,
) -> dict:
    """Score all captured frames with the current anomaly model and flag outliers.

    Args:
        version_dir: Directory containing captured baseline PNGs.
        camera_id: Camera ID to find the corresponding model.
        models_dir: Root models directory (data/models).
        exports_dir: Root exports directory (data/exports) for OpenVINO models.
        flag_percentile: Frames above this percentile are flagged (0.99 = top 1%).
        progress_callback: Optional progress reporting function.

    Returns:
        Dict with 'flagged_frames', 'score_stats', 'threshold', 'skipped' (if no model).
    """
    try:
        return _run_review(
            version_dir, camera_id, models_dir, exports_dir,
            flag_percentile, progress_callback,
        )
    except Exception as exc:
        logger.error("post_review.failed", error=str(exc), camera=camera_id)
        return {"skipped": True, "reason": f"Review failed: {exc}"}


def _find_model(camera_id: str, models_dir: Path, exports_dir: Path) -> Path | None:
    """Locate the best available runnable model file for the camera.

    Prefers OpenVINO IR (``model.xml``) from ``exports_dir``, then exported
    TorchScript/PyTorch runtime artifacts (``model.pt``) from ``exports_dir``
    or ``models_dir``.  Raw Lightning ``.ckpt`` files are never returned because
    neither OpenVINO nor direct runtime scoring can execute them.
    """
    safe_id = _validate_camera_id(camera_id)

    # OpenVINO export (preferred for lightweight CPU review)
    ov_dir = _contained_camera_dir(exports_dir, safe_id)
    if ov_dir is not None:
        ov_candidates = sorted(
            (p for p in ov_dir.glob("**/model.xml") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if ov_candidates:
            return ov_candidates[0]

    # Exported PyTorch runtime artifact (model.pt)
    pt_candidates: list[Path] = []
    for root in (exports_dir, models_dir):
        cam_dir = _contained_camera_dir(root, safe_id)
        if cam_dir is not None:
            pt_candidates.extend(
                p for p in cam_dir.glob("**/model.pt") if p.is_file()
            )
    if pt_candidates:
        pt_candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return pt_candidates[0]

    return None


def _build_frame_scorer(
    model_path: Path,
    *,
    camera_id: str = "unknown",
) -> tuple[Callable[[np.ndarray], float] | None, str | None]:
    """Build a frame->score callable for a supported ``model.xml`` or ``model.pt``."""
    suffix = model_path.suffix.lower()
    if suffix == ".xml":
        try:
            import openvino as ov
        except ImportError:
            logger.warning(
                "post_review.no_openvino",
                msg="OpenVINO not installed, skipping review",
            )
            return None, "OpenVINO runtime not available"

        core = ov.Core()
        ov_model = core.read_model(str(model_path))
        compiled = core.compile_model(ov_model, "CPU")
        input_layer = compiled.input(0)
        _, _, model_h, model_w = input_layer.shape
        output_layer = compiled.output(0)

        def _score_ov(img: np.ndarray) -> float:
            resized = cv2.resize(img, (model_w, model_h))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]  # (1, C, H, W)
            result = compiled({input_layer: blob})
            return float(np.max(result[output_layer]))

        return _score_ov, None

    if suffix == ".pt":
        from argus.anomaly.detector import AnomalibDetector

        detector = AnomalibDetector(
            model_path=model_path,
            enable_calibration=False,
            inference_backend="auto",
            camera_id=camera_id,
        )
        if not detector.load():
            return None, f"Failed to load PyTorch model: {model_path.name}"

        def _score_pt(img: np.ndarray) -> float:
            pred = detector.predict(img)
            if getattr(pred, "detection_failed", False):
                raise RuntimeError("PyTorch anomaly detector prediction failed")
            return float(pred.anomaly_score)

        return _score_pt, None

    return None, f"Unsupported model format for post-capture review: {model_path.suffix}"


def _run_review(
    version_dir: Path,
    camera_id: str,
    models_dir: Path,
    exports_dir: Path,
    flag_percentile: float,
    progress_callback: Callable[[int, str], None] | None,
) -> dict:
    # --- Locate model ---
    model_path = _find_model(camera_id, models_dir, exports_dir)
    if model_path is None:
        return {"skipped": True, "reason": f"No trained model found for {camera_id}"}

    score_frame, unavailable_reason = _build_frame_scorer(
        model_path, camera_id=camera_id,
    )
    if score_frame is None:
        return {"skipped": True, "reason": unavailable_reason or "Model scorer unavailable"}

    # --- Collect frame paths ---
    frames = sorted(version_dir.glob("*.png"))
    if not frames:
        return {"skipped": True, "reason": "No PNG frames found in version directory"}

    total = len(frames)
    scores: list[float] = []
    filenames: list[str] = []
    skipped_frames = 0

    for idx, frame_path in enumerate(frames):
        try:
            img = cv2.imread(str(frame_path))
            if img is None:
                logger.warning("post_review.read_failed", path=str(frame_path))
                skipped_frames += 1
                continue

            score = score_frame(img)
            if not np.isfinite(score):
                logger.warning("post_review.nan_score", path=frame_path.name)
                skipped_frames += 1
                continue

            scores.append(score)
            filenames.append(frame_path.name)

        except Exception as exc:
            logger.warning("post_review.frame_error", path=frame_path.name, error=str(exc))
            skipped_frames += 1
            continue

        if progress_callback is not None:
            pct = int((idx + 1) / total * 100)
            progress_callback(pct, f"Scored {idx + 1}/{total}")

    if not scores:
        return {"skipped": True, "reason": "All frames failed inference"}

    # --- Flag outliers ---
    scores_arr = np.array(scores, dtype=np.float64)
    threshold = float(np.percentile(scores_arr, flag_percentile * 100))

    flagged: list[dict] = []
    for fname, score in zip(filenames, scores):
        if score >= threshold:
            flagged.append({"filename": fname, "score": round(score, 6)})
            # Update sidecar JSON if it exists
            _update_sidecar(version_dir / fname, score)

    review = {
        "total_frames": total,
        "scored_frames": len(scores),
        "skipped_frames": skipped_frames,
        "flagged_count": len(flagged),
        "flag_percentile": flag_percentile,
        "threshold_score": round(threshold, 6),
        "score_stats": {
            "min": round(float(scores_arr.min()), 6),
            "max": round(float(scores_arr.max()), 6),
            "mean": round(float(scores_arr.mean()), 6),
            "std": round(float(scores_arr.std()), 6),
        },
        "flagged_frames": flagged,
    }

    # Persist review.json
    review_path = version_dir / "review.json"
    review_path.write_text(json.dumps(review, indent=2), encoding="utf-8")
    logger.info(
        "post_review.complete",
        camera=camera_id,
        total=total,
        flagged=len(flagged),
        threshold=round(threshold, 6),
    )

    return review


def _update_sidecar(frame_path: Path, score: float) -> None:
    """Add flagged/anomaly_score fields to the frame's sidecar JSON (if it exists)."""
    sidecar = frame_path.with_suffix(".json")
    if not sidecar.exists():
        return
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        data["flagged"] = True
        data["anomaly_score"] = round(score, 6)
        sidecar.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("post_review.sidecar_update_failed", path=str(sidecar), error=str(exc))
