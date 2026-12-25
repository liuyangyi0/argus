"""Anomalib-based anomaly detection.

Wraps Anomalib models (PatchCore, EfficientAD, AnomalyDINO) for inference.
Only requires "normal" images for training — any deviation from the learned
normal appearance is flagged as anomalous with a score and heatmap.
"""

from __future__ import annotations

import inspect
import json
import threading
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import structlog

from argus.anomaly.calibration_guard import CalibrationScoreError, validate_calibration_range
from argus.core.model_status import ModelStatus

logger = structlog.get_logger()


def _torch_module_device(module: object) -> object | None:
    """Return the first torch device used by a module's parameters or buffers."""
    for attr_name in ("parameters", "buffers"):
        values = getattr(module, attr_name, None)
        if not callable(values):
            continue
        try:
            for tensor in values():
                device = getattr(tensor, "device", None)
                if device is not None:
                    return device
        except Exception:
            continue
    return None


def _move_tensor_to_module(tensor: object, module: object) -> object:
    """Move a torch tensor to the module device when the module exposes one."""
    device = _torch_module_device(module)
    to = getattr(tensor, "to", None)
    if device is not None and callable(to):
        return to(device)
    return tensor


@dataclass
class AnomalyResult:
    """Result of anomaly detection on a single frame."""

    anomaly_score: float  # 0.0 = normal, 1.0 = highly anomalous
    anomaly_map: np.ndarray | None  # per-pixel anomaly heatmap (H, W), 0-1
    is_anomalous: bool
    threshold: float
    detection_failed: bool = False  # True when prediction errored out
    raw_score: float | None = None  # Pre-calibration score (None if no calibration)
    # Stable model-output evidence for cross-frame/candidate calibration.  These
    # fields intentionally sit beside (rather than replace) the legacy score and
    # per-frame-normalized heatmap contract above.
    model_score: float | None = None
    model_anomaly_map: np.ndarray | None = None
    model_output_space: str | None = None
    model_output_comparable: bool = False
    model_input_variant: str = "scene_stable:unmasked"


@dataclass
class DetectorStatus:
    """Current operational status of the anomaly detector (DET-004)."""

    mode: str  # "anomalib" or "ssim_fallback"
    model_path: str | None
    model_loaded: bool
    threshold: float
    ssim_calibration_progress: float  # 0.0 to 1.0, relevant in SSIM mode
    ssim_calibrated: bool
    ssim_noise_floor: float | None
    is_quantized: bool = False  # True when the loaded model contains INT8 ops
    minmax_broken: bool = False  # True when PostProcessor MinMax is not fit (sigmoid fallback)


class AnomalibDetector:
    """Anomaly detection using Anomalib models.

    Supports loading pre-trained models for inference. Training is handled
    separately via scripts/train_model.py.

    For cold-start (no trained model available), falls back to a simple
    SSIM-based comparison against baseline images.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        threshold: float = 0.7,
        image_size: tuple[int, int] = (256, 256),
        ssim_baseline_frames: int = 15,
        ssim_sensitivity: float = 50.0,
        ssim_midpoint: float = 0.015,
        ssim_global_change_suppress_fraction: float = 0.04,
        enable_calibration: bool = True,
        inference_backend: str = "auto",
        camera_id: str = "unknown",
    ):
        self.threshold = threshold
        self.image_size = image_size
        self._model_path = Path(model_path) if model_path else None
        self._engine = None
        self._loaded = False
        self._inference_backend = inference_backend
        self.status = ModelStatus(
            name="anomaly",
            camera_id=camera_id,
            image_size=image_size,
            model_path=str(self._model_path) if self._model_path else None,
        )
        self.status.set_extra(expected_backend=inference_backend)
        self._enable_calibration = enable_calibration
        self._calibration_scores: np.ndarray | None = None  # sorted scores for p-value
        self._calibration_n: int = 0
        self._calibration_topology: dict[str, object] | None = None
        self._ssim_baseline_frames = max(1, int(ssim_baseline_frames))
        self._ssim_sensitivity = ssim_sensitivity
        self._ssim_midpoint = ssim_midpoint
        self._ssim_global_change_suppress_fraction = (
            float(ssim_global_change_suppress_fraction)
            if ssim_global_change_suppress_fraction > 0
            else 0.0
        )
        self._ssim_baseline_count = 0
        self._ssim_noise_floor: float | None = None
        self._ssim_global_suppress_remaining = 0
        self._ssim_global_suppress_cooldown_frames = 8
        self._ssim_calibration_max_noise_sample = 0.12
        self._ssim_calibration_resets = 0
        self._reload_lock = threading.Lock()
        self._ssim_lock = threading.Lock()  # protects SSIM baseline calibration state
        self._minmax_broken = False  # True when PostProcessor MinMax is not fit
        self._model_output_space_hint = "anomalib_postprocessed"
        # Multi-channel fusion support (Plan A stores tensor, Plan B will use it)
        self._latest_fused_tensor: np.ndarray | None = None

    @staticmethod
    def _parse_image_size(raw_size: object) -> tuple[int, int] | None:
        if isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size > 0:
            return (raw_size, raw_size)
        if (
            isinstance(raw_size, (list, tuple))
            and len(raw_size) == 2
            and int(raw_size[0]) > 0
            and int(raw_size[1]) > 0
        ):
            return (int(raw_size[0]), int(raw_size[1]))
        return None

    def _infer_model_image_size(self, model_path: Path) -> tuple[int, int] | None:
        """Infer deployed model input size as ``(width, height)``.

        Training smoke and production exports can use non-default image sizes.
        The detector must feed the loaded inferencer the model's real shape,
        otherwise OpenVINO rejects tensors such as 256x256 for a 64x64 model.
        """
        search_dirs: list[Path] = []
        base_dir = model_path if model_path.is_dir() else model_path.parent
        for depth in range(3):
            candidate = base_dir if depth == 0 else base_dir.parents[depth - 1] if depth - 1 < len(base_dir.parents) else None
            if candidate is not None and candidate not in search_dirs:
                search_dirs.append(candidate)

        for directory in search_dirs:
            for meta_name in ("metadata.json", "artifact.json"):
                metadata_path = directory / meta_name
                if not metadata_path.is_file():
                    continue
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    if not isinstance(metadata, dict):
                        continue
                    parsed = self._parse_image_size(metadata.get("image_size"))
                    if parsed is not None:
                        return parsed
                except Exception as exc:
                    logger.debug(
                        "anomaly.metadata_image_size_skip",
                        path=str(metadata_path),
                        error=str(exc),
                    )

        if model_path.suffix.lower() != ".xml":
            return None

        try:
            import openvino as ov

            model = ov.Core().read_model(str(model_path))
            inputs = model.inputs
            if not inputs:
                return None
            shape = list(inputs[0].partial_shape)
            dims: list[int | None] = []
            for dim in shape:
                dims.append(int(dim.get_length()) if dim.is_static else None)
            if len(dims) == 4:
                # Prefer NCHW, but tolerate NHWC for future exports.
                if dims[2] and dims[3] and dims[1] in {1, 3, 4, 5}:
                    return (dims[3], dims[2])
                if dims[1] and dims[2] and dims[3] in {1, 3, 4, 5}:
                    return (dims[2], dims[1])
            if len(dims) == 3 and dims[0] and dims[1]:
                return (dims[1], dims[0])
        except Exception as exc:
            logger.debug(
                "anomaly.model_image_size_infer_failed",
                path=str(model_path),
                error=str(exc),
            )
        return None

    def _sync_image_size_from_model(self, model_path: Path) -> None:
        image_size = self._infer_model_image_size(model_path)
        if image_size is None or image_size == self.image_size:
            return
        old_size = self.image_size
        self.image_size = image_size
        self.status.image_size = image_size
        logger.info(
            "anomaly.model_image_size_synced",
            path=str(model_path),
            old_size=old_size,
            image_size=image_size,
        )

    def load(self) -> bool:
        """Load the Anomalib model for inference.

        Returns True if model loaded successfully, False if no model available.
        """
        strict_backend = self._inference_backend != "auto"
        if self._model_path is None or not self._model_path.exists():
            if strict_backend:
                error = f"{self._inference_backend}: no deployable model found"
                self.status.mark_load_failed(error)
                raise RuntimeError(error)
            logger.warning(
                "anomaly.no_model",
                path=str(self._model_path),
                msg="No trained model found, using SSIM fallback",
                threshold=self.threshold,
            )
            self.status.mark_loaded(backend="ssim-fallback", image_size=self.image_size)
            self.status.set_extra(reason="no_model_found")
            return False

        suffix = self._model_path.suffix.lower()
        if suffix == ".ckpt":
            error = "unsupported_checkpoint"
            logger.error(
                "anomaly.unsupported_checkpoint",
                path=str(self._model_path),
                msg="Lightning checkpoint is not deployable; use model.pt or model.xml",
            )
            self.status.mark_load_failed(error)
            if strict_backend:
                raise RuntimeError(error)
            return False

        if self._inference_backend in {"torch-cuda", "torch-cpu"} and suffix != ".pt":
            error = f"{self._inference_backend} requires model.pt, got {suffix or '<none>'}"
            logger.error(
                "anomaly.backend_artifact_mismatch",
                backend=self._inference_backend,
                path=str(self._model_path),
                error=error,
            )
            self.status.mark_load_failed(error)
            raise RuntimeError(error)

        if self._inference_backend == "openvino" and suffix != ".xml":
            error = f"openvino requires model.xml, got {suffix or '<none>'}"
            logger.error(
                "anomaly.backend_artifact_mismatch",
                backend=self._inference_backend,
                path=str(self._model_path),
                error=error,
            )
            self.status.mark_load_failed(error)
            raise RuntimeError(error)

        # Detect CUDA availability once
        _cuda_available = False
        try:
            import torch
            _cuda_available = torch.cuda.is_available()
        except ImportError:
            pass

        if self._inference_backend == "torch-cuda":
            if not _cuda_available:
                error = "torch-cuda requested but torch.cuda.is_available() is false"
                self.status.mark_load_failed(error)
                raise RuntimeError(error)
            if self._try_load_torch(device="cuda"):
                return True
            error = self.status.last_error or "torch-cuda load failed"
            raise RuntimeError(error)

        if self._inference_backend == "torch-cpu":
            if self._try_load_torch(device="cpu"):
                return True
            error = self.status.last_error or "torch-cpu load failed"
            raise RuntimeError(error)

        if self._inference_backend == "openvino":
            try:
                from anomalib.deploy import OpenVINOInferencer
                self._engine = OpenVINOInferencer(path=self._model_path)
                self._loaded = True
                self._sync_image_size_from_model(self._model_path)
                self._check_minmax_normalization()
                logger.info("anomaly.model_loaded_openvino", path=str(self._model_path))
                self._load_calibration()
                self.status.mark_loaded(
                    backend="openvino",
                    model_path=str(self._model_path),
                    image_size=self.image_size,
                )
                return True
            except Exception as e:
                error = f"openvino: {e}"
                logger.warning("anomaly.openvino_failed", error=str(e))
                self.status.mark_load_failed(error)
                raise RuntimeError(error) from e

        # When CUDA is available, prefer Torch+CUDA over OpenVINO (which
        # defaults to CPU).  This avoids the 10-40x slowdown observed when
        # anomaly inference runs on CPU instead of GPU.
        if _cuda_available:
            if self._try_load_torch(device="cuda"):
                return True
            # CUDA Torch failed — fall through to OpenVINO / CPU Torch

        # OpenVINO path (CPU) — used when CUDA is unavailable or Torch failed
        if suffix in (".xml", ".onnx", ".bin"):
            try:
                from anomalib.deploy import OpenVINOInferencer
                self._engine = OpenVINOInferencer(path=self._model_path)
                self._loaded = True
                self._sync_image_size_from_model(self._model_path)
                self._check_minmax_normalization()
                logger.info("anomaly.model_loaded_openvino", path=str(self._model_path))
                self._load_calibration()
                self.status.mark_loaded(
                    backend="openvino",
                    model_path=str(self._model_path),
                    image_size=self.image_size,
                )
                return True
            except Exception as e:
                logger.warning("anomaly.openvino_failed", error=str(e))
                self.status.mark_load_failed(f"openvino: {e}")

        # Final fallback: Torch on CPU
        if not _cuda_available:
            if self._try_load_torch(device="cpu"):
                return True

        logger.error("anomaly.load_failed", path=str(self._model_path))
        self.status.mark_load_failed("all backends failed")
        return False

    def _try_load_torch(self, device: str = "cpu") -> bool:
        """Attempt to load the model via TorchInferencer on the given device."""
        try:
            import os
            os.environ.setdefault("TRUST_REMOTE_CODE", "1")
            from anomalib.deploy import TorchInferencer
            self._engine = TorchInferencer(
                path=self._model_path,
                device=device,
            )
            self._loaded = True
            self._check_minmax_normalization()
            logger.info(
                "anomaly.model_loaded_torch",
                path=str(self._model_path),
                device=device,
            )
            self._sync_image_size_from_model(self._model_path)
            self._load_calibration()
            self.status.mark_loaded(
                backend=f"torch-{device}",
                model_path=str(self._model_path),
                image_size=self.image_size,
            )
            return True
        except Exception as e:
            logger.warning("anomaly.torch_load_failed", device=device, error=str(e))
            self.status.mark_load_failed(f"torch-{device}: {e}")
            return False

    def _load_inferencer_for_backend(self, model_path: Path):
        """Load an inferencer for the configured backend policy."""
        import os

        suffix = model_path.suffix.lower()
        if suffix == ".ckpt":
            raise ValueError(
                "Lightning checkpoint is not deployable; use model.pt or model.xml"
            )

        # Detectors restored from state created before backend policies were
        # introduced may not carry this attribute.  Preserve the historical
        # auto-selection behaviour for those instances.
        backend_policy = getattr(self, "_inference_backend", "auto")
        if backend_policy == "openvino":
            if suffix != ".xml":
                raise ValueError(f"openvino requires model.xml, got {suffix or '<none>'}")
            from anomalib.deploy import OpenVINOInferencer

            return OpenVINOInferencer(path=model_path), "openvino"

        if backend_policy in {"torch-cuda", "torch-cpu"}:
            if suffix != ".pt":
                raise ValueError(
                    f"{backend_policy} requires model.pt, got {suffix or '<none>'}"
                )
            if backend_policy == "torch-cuda":
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError("torch-cuda requested but torch.cuda.is_available() is false")
                device = "cuda"
            else:
                device = "cpu"

            os.environ.setdefault("TRUST_REMOTE_CODE", "1")
            from anomalib.deploy import TorchInferencer

            return TorchInferencer(path=model_path, device=device), f"torch-{device}"

        # Align "auto" priority with load(): prefer Torch+CUDA when CUDA is
        # available, then OpenVINO for IR/ONNX/directory artifacts, then Torch CPU.
        cuda_available = False
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except ImportError:
            pass

        def _try_torch(device: str):
            os.environ.setdefault("TRUST_REMOTE_CODE", "1")
            from anomalib.deploy import TorchInferencer

            try:
                return TorchInferencer(path=model_path, device=device), f"torch-{device}"
            except TypeError:
                return TorchInferencer(path=model_path), f"torch-{device}"

        last_error: Exception | None = None

        if cuda_available and suffix not in (".xml", ".onnx", ".bin"):
            try:
                return _try_torch("cuda")
            except Exception as exc:
                last_error = exc

        if suffix in (".xml", ".onnx", ".bin", ""):
            try:
                from anomalib.deploy import OpenVINOInferencer

                return OpenVINOInferencer(path=model_path), "openvino"
            except Exception as exc:
                last_error = exc

        if not cuda_available or suffix == ".pt":
            try:
                return _try_torch("cpu")
            except Exception as exc:
                last_error = exc

        if last_error is not None:
            raise last_error
        raise RuntimeError(f"Unable to load model inferencer for {model_path}")

    def _check_minmax_normalization(self) -> None:
        """Detect broken PostProcessor MinMax normalization.

        Anomalib persists the fitted values in ``image_min/image_max`` and
        ``pixel_min/pixel_max``.  Its metric objects are reset after validation,
        so inspecting metric ``min/max`` (the previous implementation) falsely
        classified correctly exported Torch models as broken.
        """
        self._minmax_broken = False
        self._model_output_space_hint = "anomalib_postprocessed"
        try:
            model = getattr(self._engine, "model", None)
            if model is None:
                return
            pp = getattr(model, "post_processor", None)
            if pp is None:
                return
            if getattr(pp, "enable_normalization", True) is False:
                self._model_output_space_hint = "anomalib_unscaled"
                return

            persisted: dict[str, tuple[float, float]] = {}
            for level in ("image", "pixel"):
                min_value = getattr(pp, f"{level}_min", None)
                max_value = getattr(pp, f"{level}_max", None)
                if min_value is None or max_value is None:
                    continue
                persisted[level] = (float(min_value), float(max_value))
            if not persisted:
                # OpenVINO and older exported wrappers may not expose the Python
                # post-processor object.  Their graph output remains one stable
                # inferencer space and will be calibrated by an exact binding ID.
                return

            invalid = {
                level: (minimum, maximum)
                for level, (minimum, maximum) in persisted.items()
                if (
                    not np.isfinite(minimum)
                    or not np.isfinite(maximum)
                    or minimum >= maximum
                )
            }
            if invalid:
                self._minmax_broken = True
                logger.warning(
                    "anomaly.minmax_not_fit",
                    invalid=invalid,
                    msg="PostProcessor MinMax not fit — using raw score with sigmoid normalization",
                )
        except Exception:
            logger.debug("detector.postprocessor_calibration_failed", exc_info=True)

    def calibrate_raw_scores(self, baseline_dir: Path | None = None) -> None:
        """Calibrate raw score normalization using baseline images.

        When MinMax is broken, this method runs baseline images through the
        inner model to determine the normal score range, then sets a sigmoid
        midpoint at mean + 3*std. Call this after load() when _minmax_broken.
        """
        if not self._minmax_broken or not self._loaded:
            return
        if baseline_dir is None or not baseline_dir.is_dir():
            return

        import torch
        model = self._engine.model
        inner = getattr(model, "model", model)
        pre_processor = getattr(model, "pre_processor", None)
        scores = []
        for img_path in sorted(baseline_dir.iterdir())[:30]:
            if img_path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            resized = cv2.resize(frame, self.image_size)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            inp = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
            if callable(pre_processor):
                inp = pre_processor(inp)
            inp = _move_tensor_to_module(inp, inner)
            with torch.no_grad():
                out = inner(inp)
            raw = float(out.pred_score.squeeze().item())
            if np.isfinite(raw):
                scores.append(raw)

        if len(scores) >= 3:
            mean = float(np.mean(scores))
            std = max(float(np.std(scores)), 1.0)
            self._raw_score_midpoint = mean + 3 * std
            self._raw_score_scale = std * 3
            logger.info(
                "anomaly.raw_score_calibrated",
                n_baselines=len(scores),
                mean=round(mean, 2),
                std=round(std, 2),
                midpoint=round(self._raw_score_midpoint, 2),
                scale=round(self._raw_score_scale, 2),
            )
        else:
            logger.warning(
                "anomaly.raw_score_calibration_insufficient",
                n_baselines=len(scores),
                msg="Not enough baselines for calibration, using default sigmoid",
            )

    def _normalize_raw_score(self, raw_val: float) -> float:
        """Normalize a raw PatchCore score to 0-1 using sigmoid.

        Uses calibrated midpoint/scale if available, otherwise defaults.
        """
        import math
        midpoint = getattr(self, "_raw_score_midpoint", 55.0)
        scale = getattr(self, "_raw_score_scale", 8.0)
        return 1.0 / (1.0 + math.exp(-(raw_val - midpoint) / scale))

    @staticmethod
    def _extract_calibration_topology(cal_path: Path) -> dict[str, object]:
        """Extract topology metadata from calibration.json (defaults to full-frame)."""
        default_topology: dict[str, object] = {
            "multiscale": False,
            "tile_size": None,
            "pyramid_mode": False,
        }
        try:
            raw_cal = json.loads(cal_path.read_text(encoding="utf-8"))
        except Exception:
            return default_topology
        if not isinstance(raw_cal, dict):
            return default_topology
        topo = raw_cal.get("topology")
        if isinstance(topo, dict):
            return {
                "multiscale": bool(topo.get("multiscale", False)),
                "tile_size": topo.get("tile_size"),
                "pyramid_mode": bool(topo.get("pyramid_mode", False)),
            }
        if any(k in raw_cal for k in ("multiscale", "tile_size", "pyramid_mode")):
            return {
                "multiscale": bool(raw_cal.get("multiscale", False)),
                "tile_size": raw_cal.get("tile_size"),
                "pyramid_mode": bool(raw_cal.get("pyramid_mode", False)),
            }
        return default_topology

    def _load_calibration(self) -> None:
        """Load conformal calibration data from calibration.json near the model.

        Versioned artifacts cannot inherit calibration from outside their own
        export run. Legacy artifacts retain the original four-level search.
        """
        self._calibration_scores = None
        self._calibration_n = 0
        self._calibration_topology = None
        if not getattr(self, "_enable_calibration", True) or self._model_path is None:
            return

        from argus.anomaly.artifacts import runtime_calibration_scope

        try:
            scope = runtime_calibration_scope(self._model_path)
        except Exception as exc:
            # Invalid manifest boundaries cannot degrade to legacy ancestor
            # lookup or a nominally loaded, uncalibrated model.
            self._loaded = False
            self._engine = None
            raise RuntimeError("Runtime calibration manifest is invalid") from exc
        try:
            from argus.alerts.calibration import ConformalCalibrator

            for _label, cal_path in scope.candidates:
                if cal_path.exists():
                    scores = ConformalCalibrator.load_sorted_scores(cal_path)
                    if scores is not None:
                        validate_calibration_range(scores, image_threshold=self.threshold)
                        self._calibration_scores = scores
                        self._calibration_n = len(scores)
                        self._calibration_topology = self._extract_calibration_topology(cal_path)
                        logger.info(
                            "anomaly.calibration_loaded",
                            path=str(cal_path),
                            n_samples=self._calibration_n,
                            topology=self._calibration_topology,
                        )
                    else:
                        if scope.manifest is not None:
                            raise ValueError("Manifest calibration has no valid sorted finite scores")
                        logger.info(
                            "anomaly.calibration_no_scores",
                            path=str(cal_path),
                            msg="calibration.json found but no sorted_scores, skipping p-value calibration",
                        )
                    return

            if scope.calibration_required:
                raise ValueError("Manifest requires a missing calibration.json")
            logger.debug("anomaly.no_calibration", msg="No calibration.json found near model")
        except Exception as e:
            logger.warning("anomaly.calibration_load_failed", error=str(e))
            # A known-unusable score table cannot be silently ignored even
            # when it belongs to a legacy model with no artifact manifest.
            if scope.manifest is not None or isinstance(e, CalibrationScoreError):
                self._loaded = False
                self._engine = None
                self._calibration_scores = None
                self._calibration_n = 0
                self._calibration_topology = None
                if isinstance(e, CalibrationScoreError):
                    raise RuntimeError(str(e)) from e
                raise RuntimeError("Versioned model calibration could not be loaded") from e

    def _prepare_calibration_bundle_for_path(
        self, model_path: Path
    ) -> tuple[np.ndarray | None, int, dict[str, object] | None]:
        """Validate candidate sidecars (scores + topology) without mutating live state."""
        from copy import copy

        candidate = copy(self)
        candidate._model_path = model_path
        candidate._load_calibration()
        return (
            candidate._calibration_scores,
            candidate._calibration_n,
            getattr(candidate, "_calibration_topology", None),
        )

    def _prepare_calibration_for_path(self, model_path: Path) -> tuple[np.ndarray | None, int]:
        """Validate candidate sidecars without changing any live runtime state."""
        scores, n, _topology = self._prepare_calibration_bundle_for_path(model_path)
        return scores, n

    def _apply_calibration(self, raw_score: float) -> float:
        """Convert a raw anomaly score to a calibrated p-value.

        p_value = (number of calibration scores >= raw_score) / n_samples

        Higher p-value means more calibration samples had scores at or above
        this level, so the observation is more "normal". We invert it so that
        a higher calibrated score still means more anomalous:
        calibrated_score = 1 - p_value
        """
        if self._calibration_scores is None:
            return raw_score

        # searchsorted with side='left' gives the index of the first score >= raw_score
        # So n - index = number of scores >= raw_score
        idx = np.searchsorted(self._calibration_scores, raw_score, side="left")
        n_ge = self._calibration_n - idx
        p_value = n_ge / self._calibration_n
        calibrated = 1.0 - p_value
        return max(0.0, min(calibrated, 1.0))

    def predict(
        self,
        frame: np.ndarray,
        fused_tensor: np.ndarray | None = None,
        apply_calibration: bool = True,
    ) -> AnomalyResult:
        """Run anomaly detection on a frame.

        Args:
            frame: BGR image from camera (after person masking).
            fused_tensor: Optional multi-channel tensor from ModalityFusion
                (e.g. 4-ch RGB+DoLP or 5-ch RGB+DoLP+NIR).  Plan A (current):
                ignored — detector uses 3-ch visible frame only.  Plan B
                (future): will be passed to a model trained on multi-channel
                input for improved detection under specular reflection.
            apply_calibration: When False, skip per-call conformal calibration
                so higher-level wrappers (e.g. MultiScaleDetector) can aggregate
                raw scores across tiles before applying calibration once.

        Returns:
            AnomalyResult with anomaly score and heatmap.
        """
        # Plan A: fused_tensor is stored for future multi-channel model
        # support but not yet consumed by the detector.
        if fused_tensor is not None:
            self._latest_fused_tensor = fused_tensor
        if self._loaded and self._engine is not None:
            return self._predict_anomalib(frame, apply_calibration=apply_calibration)
        backend_policy = getattr(self, "_inference_backend", "auto")
        if backend_policy != "auto":
            error = f"{backend_policy}: model not loaded; SSIM fallback is forbidden"
            status = getattr(self, "status", None)
            if status is not None:
                status.mark_inference_failure(error)
            logger.error(
                "anomaly.strict_backend_unloaded",
                backend=backend_policy,
                camera_id=getattr(status, "camera_id", "unknown"),
                error=error,
            )
            return self._safe_result()
        return self._predict_ssim_fallback(frame)

    def predict_batch(self, frames: list[np.ndarray]) -> list[AnomalyResult]:
        """Run anomaly detection on a batch of frames.

        Processes each frame independently (Anomalib models don't natively
        support batch inference), but avoids per-call overhead by reusing
        the loaded model reference.

        Args:
            frames: List of BGR images.

        Returns:
            List of AnomalyResult, one per frame.
        """
        return [self.predict(frame) for frame in frames]

    def _predict_anomalib(
        self,
        frame: np.ndarray,
        apply_calibration: bool = True,
    ) -> AnomalyResult:
        """Predict using loaded Anomalib model."""
        # Validate frame
        if frame is None or frame.size == 0:
            logger.warning("anomaly.invalid_frame", msg="Empty or None frame")
            return self._safe_result()

        try:
            with self._reload_lock:
                engine = self._engine
                image_size = self.image_size
                minmax_broken = self._minmax_broken
                if engine is None:
                    return self._safe_result()

                # Resize to model's expected input size
                resized = cv2.resize(frame, image_size)

                # Convert BGR to RGB for anomalib
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

                # When PostProcessor MinMax is not fit, the normalized score is
                # always 1.0 (useless). Use the raw inner model score directly
                # to avoid running inference twice.
                if minmax_broken:
                    import torch
                    model = engine.model
                    inner = getattr(model, "model", model)
                    inp = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
                    pre_processor = getattr(model, "pre_processor", None)
                    if callable(pre_processor):
                        inp = pre_processor(inp)
                    inp = _move_tensor_to_module(inp, inner)
                    with torch.no_grad():
                        raw_out = inner(inp)
                    raw_val = float(raw_out.pred_score.squeeze().item())
                    if not np.isfinite(raw_val):
                        return self._safe_result()
                    anomaly_score = self._normalize_raw_score(raw_val)
                    # Use anomaly_map from inner output if available
                    prediction = raw_out
                    model_score = raw_val
                    model_output_space = "anomalib_inner_raw"
                    # A raw inner-model output is not calibrated merely because
                    # Argus can map its image score through a sigmoid fallback.
                    model_output_comparable = False
                else:
                    prediction = engine.predict(rgb)

                    # Extract score — Anomalib 2.x returns Tensors, not numpy
                    raw_score = prediction.pred_score
                    if hasattr(raw_score, "item"):
                        anomaly_score = float(raw_score.squeeze().item())
                    else:
                        anomaly_score = float(raw_score)

                    if not np.isfinite(anomaly_score):
                        logger.error(
                            "anomaly.nan_score",
                            raw_score=str(prediction.pred_score),
                            msg="Model returned NaN/Inf score, treating as normal",
                        )
                        return self._safe_result()
                    model_score = anomaly_score
                    model_output_space = self._model_output_space_hint
                    model_output_comparable = True

                # Clamp to valid range
                anomaly_score = max(0.0, min(anomaly_score, 1.0))

                # Apply conformal calibration if available and enabled
                raw_score_out = None
                if apply_calibration and self._calibration_scores is not None:
                    raw_score_out = anomaly_score
                    anomaly_score = self._apply_calibration(anomaly_score)

                anomaly_map = None
                model_anomaly_map = None
                if prediction.anomaly_map is not None:
                    amap = prediction.anomaly_map.squeeze()
                    # Convert Tensor to numpy if needed
                    if hasattr(amap, "detach"):
                        amap = amap.detach().cpu().numpy()
                    anomaly_map = np.asarray(amap, dtype=np.float32)
                    # Preserve the inferencer's output before Argus applies its
                    # legacy, per-frame min/max visualization normalization.
                    model_anomaly_map = anomaly_map.copy()
                    # Replace NaN/Inf in heatmap
                    if not np.all(np.isfinite(anomaly_map)):
                        logger.warning("anomaly.nan_heatmap", msg="Heatmap contains NaN/Inf")
                        model_output_comparable = False
                        anomaly_map = np.nan_to_num(
                            anomaly_map, nan=0.0, posinf=1.0, neginf=0.0,
                        )
                    # Normalize to 0-1 range
                    map_min, map_max = anomaly_map.min(), anomaly_map.max()
                    if map_max > map_min:
                        anomaly_map = (anomaly_map - map_min) / (map_max - map_min)
                    else:
                        anomaly_map = np.zeros_like(anomaly_map, dtype=np.float32)

                self.status.mark_inference_success()
                return AnomalyResult(
                    anomaly_score=anomaly_score,
                    anomaly_map=anomaly_map,
                    is_anomalous=anomaly_score >= self.threshold,
                    threshold=self.threshold,
                    raw_score=raw_score_out,
                    model_score=model_score,
                    model_anomaly_map=model_anomaly_map,
                    model_output_space=model_output_space,
                    model_output_comparable=model_output_comparable,
                )
        except Exception as e:
            # Rate-limit: a silent regression (e.g. the Dinomaly2 dynamic-shape
            # crash fixed in #19) can fire this per-frame and flood logs with
            # tens of thousands of duplicates. Log at 1/10/100 then every 1000th
            # failure; the status record is still updated every frame so the
            # /api/models/status endpoint keeps a precise consecutive_failures.
            self.status.mark_inference_failure(f"{type(e).__name__}: {e}")
            n = self.status.consecutive_failures
            if n == 1 or n == 10 or n == 100 or (n % 1000 == 0 and n > 0):
                logger.error(
                    "anomaly.predict_failed",
                    error=str(e),
                    error_type=type(e).__name__,
                    consecutive_failures=n,
                )
            else:
                logger.debug(
                    "anomaly.predict_failed",
                    error=str(e),
                    consecutive_failures=n,
                )
            return self._safe_result()

    def _safe_result(self) -> AnomalyResult:
        """Return a safe default result when prediction fails.

        Sets detection_failed=True so the pipeline can distinguish between
        'no anomaly detected' and 'detection itself failed'.
        """
        return AnomalyResult(
            anomaly_score=0.0,
            anomaly_map=None,
            is_anomalous=False,
            threshold=self.threshold,
            detection_failed=True,
        )

    def _predict_ssim_fallback(self, frame: np.ndarray) -> AnomalyResult:
        """SSIM-based fallback when no Anomalib model is available.

        Uses a running average baseline (not just the first frame) and learns
        the noise floor from the first N frames. Only changes significantly
        above the noise floor are flagged as anomalies.

        This handles AI-generated video artifacts and camera sensor noise
        that would otherwise cause false positives.
        """
        import math

        if frame is None or frame.size == 0:
            return self._safe_result()

        # Resize to standard size for consistent comparison
        resized = cv2.resize(frame, self.image_size)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Phase 1: Collect baseline frames (first N frames → build avg + noise model)
        # Lock protects calibration state (_ssim_baseline_acc, _ssim_frame_diffs, etc.)
        # to prevent race conditions during concurrent SSIM predictions.
        with self._ssim_lock:
            baseline_count = self._ssim_baseline_count
            BASELINE_FRAMES = self._ssim_baseline_frames

            if baseline_count == 0:
                self._ssim_baseline_acc = gray.copy()
                self._ssim_baseline_count = 1
                self._ssim_noise_floor = 0.0
                self._ssim_global_suppress_remaining = 0
                self._ssim_frame_diffs = []
                self._ssim_calibration_resets = 0
                if BASELINE_FRAMES <= 1:
                    self._ssim_baseline = gray.copy()
                    logger.info(
                        "anomaly.ssim_calibrated",
                        baseline_frames=1,
                        noise_floor=0.0,
                        diffs="[]",
                    )
                else:
                    logger.info("anomaly.ssim_calibrating", msg="Collecting baseline frames...")
                return AnomalyResult(
                    anomaly_score=0.0, anomaly_map=None, is_anomalous=False,
                    threshold=self.threshold, detection_failed=False,
                )

            if baseline_count < BASELINE_FRAMES:
                # Track frame-to-frame differences to learn noise level
                prev = self._ssim_baseline_acc / baseline_count
                diff_to_prev = cv2.absdiff(gray, prev)
                diff_blurred = cv2.GaussianBlur(diff_to_prev, (11, 11), 0) / 255.0
                noise_sample = float(cv2.blur(diff_blurred, (16, 16)).max())
                if noise_sample > self._ssim_calibration_max_noise_sample:
                    self._ssim_baseline_acc = gray.copy()
                    self._ssim_baseline_count = 1
                    self._ssim_noise_floor = 0.0
                    self._ssim_global_suppress_remaining = 0
                    self._ssim_frame_diffs = []
                    self._ssim_calibration_resets += 1
                    logger.info(
                        "anomaly.ssim_calibration_unstable_reset",
                        camera_id=self.status.camera_id,
                        noise_sample=round(noise_sample, 4),
                        max_noise_sample=round(self._ssim_calibration_max_noise_sample, 4),
                        resets=self._ssim_calibration_resets,
                    )
                    return AnomalyResult(
                        anomaly_score=0.0, anomaly_map=None, is_anomalous=False,
                        threshold=self.threshold, detection_failed=False,
                    )
                self._ssim_frame_diffs.append(noise_sample)

                # Accumulate for average baseline
                self._ssim_baseline_acc += gray
                self._ssim_baseline_count += 1

                if baseline_count == BASELINE_FRAMES - 1:
                    # Finalize baseline and noise floor
                    self._ssim_baseline = (self._ssim_baseline_acc / self._ssim_baseline_count).astype(np.float32)
                    # Noise floor = IQR-based estimation (robust to outliers from early motion)
                    diffs = np.array(self._ssim_frame_diffs)
                    q25, q75 = float(np.percentile(diffs, 25)), float(np.percentile(diffs, 75))
                    iqr = q75 - q25
                    estimated_noise = (
                        q75 + 1.5 * iqr
                        if iqr > 0
                        else float(np.median(diffs)) * 1.5
                    )
                    self._ssim_noise_floor = min(
                        estimated_noise,
                        self._ssim_calibration_max_noise_sample,
                    )
                    logger.info(
                        "anomaly.ssim_calibrated",
                        baseline_frames=self._ssim_baseline_count,
                        noise_floor=round(self._ssim_noise_floor, 4),
                        diffs=str([round(d, 4) for d in self._ssim_frame_diffs]),
                    )
                return AnomalyResult(
                    anomaly_score=0.0, anomaly_map=None, is_anomalous=False,
                    threshold=self.threshold, detection_failed=False,
                )

            ssim_baseline = self._ssim_baseline
            ssim_noise_floor = float(self._ssim_noise_floor or 0.0)

        # Phase 2: Detection — compare against learned baseline
        diff = cv2.absdiff(gray, ssim_baseline)

        # Strong blur to suppress pixel-level noise
        diff_blur = cv2.GaussianBlur(diff, (15, 15), 0)

        # Threshold: zero out anything below noise floor (suppress background noise)
        diff_float = diff_blur / 255.0
        noise_mask = diff_float > (ssim_noise_floor * 0.5)
        diff_clean = diff_float * noise_mask.astype(np.float32)

        # Score: peak local density after noise removal
        pooled = cv2.blur(diff_clean, (16, 16))
        raw_score = float(pooled.max())

        # Subtract noise floor so only real changes produce signal
        signal = max(0.0, raw_score - ssim_noise_floor)

        # Sigmoid normalization (signal → 0-1 anomaly score)
        # After noise subtraction, signal is small (0.01-0.10 range)
        # Map so that signal ~0.01 → ~0.5 (info), ~0.03 → ~0.9 (high)
        sensitivity = self._ssim_sensitivity
        midpoint = self._ssim_midpoint
        if signal <= 0:
            anomaly_score = 0.0
        else:
            anomaly_score = 1.0 / (1.0 + math.exp(-sensitivity * (signal - midpoint)))
        anomaly_score = max(0.0, min(anomaly_score, 1.0))

        # Build anomaly map from absolute local signal, not relative peak
        # normalization. Relative scaling made weak glass reflections and
        # compression shimmer look as hot as a true foreign object whenever
        # they were the largest change in that frame. Use the same pooled
        # signal and sigmoid as the frame score so >0.5 has stable semantics.
        local_signal = np.maximum(pooled - ssim_noise_floor, 0.0)
        if np.any(local_signal > 0):
            logits = np.clip(sensitivity * (local_signal - midpoint), -60.0, 60.0)
            anomaly_map = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
            anomaly_map[local_signal <= 0] = 0.0
        else:
            anomaly_map = np.zeros_like(diff_clean, dtype=np.float32)

        hot_fraction = (
            float(np.mean(anomaly_map > 0.5)) if anomaly_map.size else 0.0
        )
        suppress_fraction = self._ssim_global_change_suppress_fraction
        global_change = False
        hot_components = 0
        largest_hot_share = 0.0
        largest_bbox_fraction = 0.0
        largest_edge_touches = 0
        if anomaly_map.size:
            hot_mask = (anomaly_map > 0.5).astype(np.uint8)
            hot_pixels = int(np.count_nonzero(hot_mask))
            if hot_pixels > 0:
                components, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
                    hot_mask, connectivity=8,
                )
                if components > 1:
                    areas = stats[1:, cv2.CC_STAT_AREA]
                    hot_components = int(len(areas))
                    largest_idx = int(np.argmax(areas)) + 1
                    largest_hot_share = float(stats[largest_idx, cv2.CC_STAT_AREA] / hot_pixels)
                    x = int(stats[largest_idx, cv2.CC_STAT_LEFT])
                    y = int(stats[largest_idx, cv2.CC_STAT_TOP])
                    w = int(stats[largest_idx, cv2.CC_STAT_WIDTH])
                    h = int(stats[largest_idx, cv2.CC_STAT_HEIGHT])
                    map_h, map_w = anomaly_map.shape[:2]
                    largest_bbox_fraction = float((w * h) / max(1, map_w * map_h))
                    largest_edge_touches = int(x <= 0) + int(y <= 0)
                    largest_edge_touches += int((x + w) >= map_w) + int((y + h) >= map_h)
        if suppress_fraction > 0 and hot_fraction >= suppress_fraction:
            # A true inserted object can cover more than the nominal hot-pixel
            # fraction on low-resolution fallback maps.  Suppress clearly broad
            # changes, or scattered changes; preserve one dominant connected
            # object near the threshold.
            broad_fraction = max(0.50, suppress_fraction * 6.0)
            edge_broad = (
                hot_fraction >= max(0.08, suppress_fraction * 2.0)
                and largest_bbox_fraction >= 0.15
                and largest_edge_touches >= 2
            )
            global_change = (
                hot_fraction >= broad_fraction
                or hot_components == 0
                or largest_hot_share < 0.5
                or edge_broad
            )

        edge_hotspot = (
            suppress_fraction > 0
            and 0 < hot_fraction <= suppress_fraction
            and hot_components == 1
            and largest_hot_share >= 0.75
            and largest_edge_touches >= 1
            and largest_bbox_fraction <= max(0.08, suppress_fraction * 2.0)
        )
        if edge_hotspot:
            logger.info(
                "anomaly.ssim_edge_hotspot_suppressed",
                camera_id=self.status.camera_id,
                score=round(anomaly_score, 3),
                hot_fraction=round(hot_fraction, 4),
                suppress_fraction=round(suppress_fraction, 4),
                largest_hot_share=round(largest_hot_share, 4),
                largest_bbox_fraction=round(largest_bbox_fraction, 4),
                largest_edge_touches=largest_edge_touches,
            )
            return AnomalyResult(
                anomaly_score=0.0,
                anomaly_map=anomaly_map,
                is_anomalous=False,
                threshold=self.threshold,
                raw_score=raw_score,
            )

        cooldown_active = False
        cooldown_remaining = 0
        triggered_global_suppress = False
        with self._ssim_lock:
            if self._ssim_global_suppress_remaining > 0:
                self._ssim_global_suppress_remaining -= 1
                cooldown_active = True
                cooldown_remaining = self._ssim_global_suppress_remaining
            elif suppress_fraction > 0 and hot_fraction >= suppress_fraction and global_change:
                self._ssim_global_suppress_remaining = max(
                    self._ssim_global_suppress_remaining,
                    self._ssim_global_suppress_cooldown_frames,
                )
                triggered_global_suppress = True

        if cooldown_active:
            logger.info(
                "anomaly.ssim_global_change_cooldown",
                camera_id=self.status.camera_id,
                score=round(anomaly_score, 3),
                hot_fraction=round(hot_fraction, 4),
                remaining_frames=cooldown_remaining,
            )
            return AnomalyResult(
                anomaly_score=0.0,
                anomaly_map=anomaly_map,
                is_anomalous=False,
                threshold=self.threshold,
                raw_score=raw_score,
            )

        if triggered_global_suppress:
            logger.info(
                "anomaly.ssim_global_change_suppressed",
                camera_id=self.status.camera_id,
                score=round(anomaly_score, 3),
                hot_fraction=round(hot_fraction, 4),
                suppress_fraction=round(suppress_fraction, 4),
                hot_components=hot_components,
                largest_hot_share=round(largest_hot_share, 4),
                largest_bbox_fraction=round(largest_bbox_fraction, 4),
                largest_edge_touches=largest_edge_touches,
            )
            return AnomalyResult(
                anomaly_score=0.0,
                anomaly_map=anomaly_map,
                is_anomalous=False,
                threshold=self.threshold,
                raw_score=raw_score,
            )

        return AnomalyResult(
            anomaly_score=anomaly_score,
            anomaly_map=anomaly_map,
            is_anomalous=anomaly_score >= self.threshold,
            threshold=self.threshold,
            raw_score=raw_score,
        )

    def get_status(self) -> DetectorStatus:
        """Return current detector operational status (DET-004)."""
        calibrated = self._ssim_baseline_count >= self._ssim_baseline_frames
        if self._loaded:
            calibration_progress = 1.0
        elif self._ssim_baseline_count > 0:
            calibration_progress = min(1.0, self._ssim_baseline_count / self._ssim_baseline_frames)
        else:
            calibration_progress = 0.0

        # Detect INT8 quantization by inspecting OpenVINO model ops
        is_quantized = False
        if self._loaded and self._engine is not None:
            is_quantized = self._detect_quantization()

        return DetectorStatus(
            mode="anomalib" if self._loaded else "ssim_fallback",
            model_path=str(self._model_path) if self._model_path else None,
            model_loaded=self._loaded,
            threshold=self.threshold,
            ssim_calibration_progress=calibration_progress,
            ssim_calibrated=calibrated,
            ssim_noise_floor=self._ssim_noise_floor,
            is_quantized=is_quantized,
            minmax_broken=self._minmax_broken,
        )

    def _detect_quantization(self) -> bool:
        """Check if the loaded OpenVINO model contains INT8 quantized ops."""
        try:
            import openvino as ov

            if self._model_path is None:
                return False

            model_xml = self._model_path
            if model_xml.suffix.lower() != ".xml":
                return False

            core = ov.Core()
            model = core.read_model(str(model_xml))

            # Check for FakeQuantize or i8 element types indicating INT8
            for op in model.get_ordered_ops():
                op_type = op.get_type_name()
                if op_type == "FakeQuantize":
                    return True
                # Check for INT8 element types in outputs
                for output in op.outputs():
                    et = output.get_element_type()
                    if "i8" in str(et) or "u8" in str(et):
                        return True
            return False
        except Exception:
            return False

    def hot_reload(self, new_model_path: Path) -> bool:
        """Hot-reload the anomaly model without stopping inference.

        Loads the new model into a temporary variable first. If loading
        succeeds, atomically swaps it in. If it fails, keeps the old model.
        Thread-safe via a lock around the engine swap.
        """
        logger.info("anomaly.hot_reload_start", path=str(new_model_path))

        try:
            if new_model_path.suffix.lower() == ".ckpt":
                raise ValueError("Lightning checkpoint is not deployable; use model.pt or model.xml")

            new_engine, backend = self._load_inferencer_for_backend(new_model_path)
            new_image_size = self._infer_model_image_size(new_model_path) or self.image_size
            (
                new_calibration,
                new_calibration_n,
                new_calibration_topology,
            ) = self._prepare_calibration_bundle_for_path(new_model_path)

            # Atomic swap
            with self._reload_lock:
                self._engine = new_engine
                self._model_path = new_model_path
                self.image_size = new_image_size
                self.status.image_size = new_image_size
                self._loaded = True
                self._check_minmax_normalization()
                self.status.mark_loaded(
                    backend=backend,
                    model_path=str(new_model_path),
                    image_size=new_image_size,
                )

                # Reload calibration data for the new model while inference is
                # paused so engine, image size, and calibration switch together.
                self._calibration_scores = new_calibration
                self._calibration_n = new_calibration_n
                self._calibration_topology = new_calibration_topology

            logger.info("anomaly.hot_reload_success", path=str(new_model_path), backend=backend)
            return True

        except Exception as e:
            logger.error("anomaly.hot_reload_failed", error=str(e), msg="Keeping old model")
            return False

    def hot_reload_with_warmup(
        self,
        new_model_path: Path,
        expected_hash: str | None = None,
        warmup_frames: list[np.ndarray] | None = None,
        warmup_count: int = 10,
        max_latency_ms: float = 500.0,
        baseline_dir: Path | None = None,
        callback: "threading.Event | None" = None,
    ) -> dict:
        """Hot-reload with SHA256 verification, warmup, and latency check.

        Runs in the calling thread (caller should spawn a thread if async needed).
        Returns a dict with status and details.
        """
        import time

        from argus.storage.model_registry import ModelRegistry

        result = {
            "success": False,
            "sha256_verified": False,
            "warmup_latency_ms": None,
            "error": None,
        }

        logger.info("anomaly.warmup_reload_start", path=str(new_model_path))

        try:
            if new_model_path.suffix.lower() == ".ckpt":
                raise ValueError(
                    "Lightning checkpoint is not deployable; use model.pt or model.xml"
                )

            if expected_hash:
                if new_model_path.is_file() and new_model_path.suffix.lower() in {".pt", ".pth", ".xml", ".bin", ".onnx"}:
                    from argus.preprocessing.scene_profile import runtime_artifact_sha256

                    actual_hash = runtime_artifact_sha256(new_model_path)[:16]
                else:
                    actual_hash = ModelRegistry._compute_dir_hash(new_model_path)
                if actual_hash != expected_hash:
                    result["error"] = (
                        f"SHA256 mismatch: expected {expected_hash}, got {actual_hash}"
                    )
                    logger.error("anomaly.warmup_sha256_mismatch", **result)
                    if callback:
                        callback.set()
                    return result
                result["sha256_verified"] = True

            # Step 2: Load new model and infer expected input size
            new_engine, backend = self._load_inferencer_for_backend(new_model_path)
            current_image_size = getattr(self, "image_size", (256, 256))
            new_image_size = self._infer_model_image_size(new_model_path) or current_image_size
            (
                new_calibration,
                new_calibration_n,
                new_calibration_topology,
            ) = self._prepare_calibration_bundle_for_path(new_model_path)

            # Warmup with baseline frames (preprocessed identically to _predict_anomalib)
            if warmup_frames is None and baseline_dir and baseline_dir.is_dir():
                warmup_frames = []
                for img_path in sorted(baseline_dir.iterdir())[:warmup_count]:
                    if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                        frame = cv2.imread(str(img_path))
                        if frame is not None:
                            warmup_frames.append(frame)

            if warmup_frames:
                latencies = []
                for frame in warmup_frames[:warmup_count]:
                    if frame is None or frame.size == 0:
                        continue
                    resized = cv2.resize(frame, new_image_size)
                    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    t0 = time.perf_counter()
                    new_engine.predict(rgb)
                    t1 = time.perf_counter()
                    latencies.append((t1 - t0) * 1000)

                avg_latency = sum(latencies) / len(latencies) if latencies else 0
                result["warmup_latency_ms"] = round(avg_latency, 1)

                if avg_latency > max_latency_ms:
                    result["error"] = (
                        f"Warmup latency {avg_latency:.1f}ms exceeds limit {max_latency_ms}ms"
                    )
                    logger.warning("anomaly.warmup_latency_exceeded", **result)
                    if callback:
                        callback.set()
                    return result

                logger.info(
                    "anomaly.warmup_complete",
                    avg_latency_ms=result["warmup_latency_ms"],
                    frames=len(latencies),
                )

            # Step 4: Atomic swap
            with self._reload_lock:
                self._engine = new_engine
                self._model_path = new_model_path
                self.image_size = new_image_size
                self._loaded = True
                self._check_minmax_normalization()

                self._calibration_scores = new_calibration
                self._calibration_n = new_calibration_n
                self._calibration_topology = new_calibration_topology
                # Legacy/restored detector instances can predate ModelStatus
                # and image-size tracking.  Model activation must still work;
                # only the optional status telemetry is skipped in that case.
                status = getattr(self, "status", None)
                if status is not None:
                    status.image_size = new_image_size
                    status.mark_loaded(
                        backend=backend,
                        model_path=str(new_model_path),
                        image_size=new_image_size,
                    )

            result["success"] = True
            logger.info("anomaly.warmup_reload_success", path=str(new_model_path))

        except Exception as e:
            result["error"] = str(e)
            logger.error("anomaly.warmup_reload_failed", error=str(e))

        if callback:
            callback.set()

        return result

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def is_calibrated(self) -> bool:
        """Whether conformal calibration data is loaded."""
        return self._calibration_scores is not None


@dataclass
class _TileInfo:
    """Coordinates of a tile within the original frame."""

    x: int
    y: int
    w: int
    h: int


class MultiScaleDetector:
    """Sliding window multi-scale anomaly detector with pyramid support.

    Wraps an AnomalibDetector and runs it on multiple overlapping tiles
    of the input frame, plus once on the full frame. This dramatically
    improves detection of small objects that get lost when a 1920×1080
    frame is squeezed down to 256×256.

    Pyramid mode (default): runs 3 levels (512/768/1024) to capture
    anomalies at different scales — small foreign objects, medium debris,
    and large structural changes. NMS merges results across levels.

    The final score is the maximum across all tiles and the full frame,
    so a small anomaly in one tile won't be diluted by normal regions.

    The heatmap is assembled by mapping each tile's anomaly_map back
    to its position in the original frame, taking the max at overlaps.
    """

    def __init__(
        self,
        base_detector: AnomalibDetector,
        tile_size: int = 512,
        tile_overlap: float = 0.25,
        pyramid_mode: bool = False,
        pyramid_sizes: list[int] | None = None,
    ):
        self._base = base_detector
        self._tile_size = tile_size
        self._tile_overlap = tile_overlap
        self._stride = max(1, int(tile_size * (1.0 - tile_overlap)))
        self.threshold = base_detector.threshold
        self._pyramid_mode = pyramid_mode
        self._pyramid_sizes = pyramid_sizes or [512, 768, 1024]
        # Pre-compute strides for each pyramid level
        self._pyramid_strides = [
            max(1, int(sz * (1.0 - tile_overlap))) for sz in self._pyramid_sizes
        ]
        self._calibration_mismatch_warned = False

    def _predict_base_uncalibrated(self, image: np.ndarray) -> AnomalyResult:
        """Invoke the base detector without per-tile conformal calibration."""
        predict_fn = self._base.predict
        side_effect = getattr(predict_fn, "side_effect", None)
        if callable(side_effect):
            try:
                params = inspect.signature(side_effect).parameters
                accepts_kw = "apply_calibration" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                accepts_kw = False
            if not accepts_kw:
                return predict_fn(image)
        return predict_fn(image, apply_calibration=False)

    def _calibration_matches_topology(self) -> bool:
        """Return True only if base calibration.json explicitly matches this multiscale setup."""
        topo = getattr(self._base, "_calibration_topology", None)
        if not isinstance(topo, dict):
            return False
        if topo.get("multiscale") is not True:
            return False
        if bool(topo.get("pyramid_mode", False)) != bool(self._pyramid_mode):
            return False
        if not self._pyramid_mode:
            cal_tile_size = topo.get("tile_size")
            if cal_tile_size is not None and int(cal_tile_size) != int(self._tile_size):
                return False
        return True

    @property
    def is_loaded(self) -> bool:
        return self._base.is_loaded

    @property
    def is_calibrated(self) -> bool:
        return self._base.is_calibrated

    @property
    def status(self) -> ModelStatus:
        return self._base.status

    def load(self) -> bool:
        return self._base.load()

    def get_status(self) -> DetectorStatus:
        return self._base.get_status()

    def hot_reload(self, new_model_path: Path) -> bool:
        ok = self._base.hot_reload(new_model_path)
        if ok:
            self._calibration_mismatch_warned = False
        return ok

    def hot_reload_with_warmup(
        self,
        new_model_path: Path,
        expected_hash: str | None = None,
        warmup_frames: list[np.ndarray] | None = None,
        warmup_count: int = 10,
        max_latency_ms: float = 500.0,
        baseline_dir: Path | None = None,
        callback: "threading.Event | None" = None,
    ) -> dict:
        result = self._base.hot_reload_with_warmup(
            new_model_path=new_model_path,
            expected_hash=expected_hash,
            warmup_frames=warmup_frames,
            warmup_count=warmup_count,
            max_latency_ms=max_latency_ms,
            baseline_dir=baseline_dir,
            callback=callback,
        )
        if isinstance(result, dict) and result.get("success"):
            self._calibration_mismatch_warned = False
        return result

    def predict_batch(self, frames: list[np.ndarray]) -> list[AnomalyResult]:
        """Run multi-scale detection on a batch of frames."""
        return [self.predict(frame) for frame in frames]

    def calibrate_raw_scores(self, baseline_dir: Path | None = None) -> None:
        return self._base.calibrate_raw_scores(baseline_dir)

    def _apply_topology_checked_score(self, score: float) -> tuple[float, float | None]:
        """Apply conformal calibration only when calibration.json matches this topology."""
        cal_scores = getattr(self._base, "_calibration_scores", None)
        has_calibration = isinstance(cal_scores, np.ndarray) and cal_scores.size > 0
        if not has_calibration:
            return score, None
        if self._calibration_matches_topology():
            return self._base._apply_calibration(score), score
        if not self._calibration_mismatch_warned:
            self._calibration_mismatch_warned = True
            logger.warning(
                "multiscale.calibration_topology_mismatch",
                calibration_topology=getattr(self._base, "_calibration_topology", None),
                tile_size=self._tile_size,
                pyramid_mode=self._pyramid_mode,
                msg=(
                    "Loaded calibration.json is full-frame or mismatched topology; "
                    "skipping conformal calibration on MultiScaleDetector to prevent "
                    "multiple-testing score inflation"
                ),
            )
        return score, None

    def predict(
        self,
        frame: np.ndarray,
        fused_tensor: np.ndarray | None = None,
    ) -> AnomalyResult:
        """Run multi-scale detection: tiles + full frame, return best score.

        Falls back to single-scale for SSIM mode (no trained model) since
        SSIM frame-diff works on the full frame and each tile would need
        its own independent calibration.

        Pyramid mode: runs 3 levels (512/768/1024) and merges results,
        capturing anomalies at different spatial scales.
        """
        # Forward fused_tensor to base detector (Plan A: stored, not consumed)
        if fused_tensor is not None:
            self._base._latest_fused_tensor = fused_tensor
        if frame is None or frame.size == 0:
            return self._base.predict(frame)

        # SSIM fallback mode: skip tiling, run full frame only
        if not self._base.is_loaded:
            return self._base.predict(frame)

        h, w = frame.shape[:2]

        # If frame is smaller than smallest tile, run single-scale while still
        # enforcing calibration topology matching when calibration is loaded.
        min_tile = (
            min(self._pyramid_sizes)
            if (self._pyramid_mode and self._pyramid_sizes)
            else self._tile_size
        )
        if h <= min_tile and w <= min_tile:
            cal_scores = getattr(self._base, "_calibration_scores", None)
            has_calibration = isinstance(cal_scores, np.ndarray) and cal_scores.size > 0
            if not has_calibration:
                return self._base.predict(frame)
            raw_result = self._predict_base_uncalibrated(frame)
            if raw_result.detection_failed:
                return raw_result
            final_score, raw_for_cal = self._apply_topology_checked_score(
                raw_result.anomaly_score
            )
            if raw_for_cal is None:
                return raw_result
            return replace(
                raw_result,
                anomaly_score=final_score,
                raw_score=raw_for_cal,
                is_anomalous=final_score >= self.threshold,
                threshold=self.threshold,
            )

        best_score = 0.0
        best_result: AnomalyResult | None = None
        all_tile_results: list[tuple[_TileInfo, AnomalyResult]] = []

        if self._pyramid_mode:
            # Pyramid: run at each scale level (512/768/1024)
            for level_idx, (pyr_size, pyr_stride) in enumerate(
                zip(self._pyramid_sizes, self._pyramid_strides)
            ):
                if h <= pyr_size and w <= pyr_size:
                    continue  # frame too small for this level
                tiles = self._generate_tiles(h, w, tile_size=pyr_size, stride=pyr_stride)
                for tile_info in tiles:
                    crop = frame[
                        tile_info.y : tile_info.y + tile_info.h,
                        tile_info.x : tile_info.x + tile_info.w,
                    ]
                    result = self._predict_base_uncalibrated(crop)
                    all_tile_results.append((tile_info, result))
                    if result.anomaly_score > best_score:
                        best_score = result.anomaly_score
                        best_result = result

            logger.debug(
                "multiscale.pyramid_result",
                levels=len(self._pyramid_sizes),
                total_tiles=len(all_tile_results),
                best_score=round(best_score, 3),
            )
        else:
            # Single tile_size mode (legacy)
            tiles = self._generate_tiles(h, w)
            for tile_info in tiles:
                crop = frame[
                    tile_info.y : tile_info.y + tile_info.h,
                    tile_info.x : tile_info.x + tile_info.w,
                ]
                result = self._predict_base_uncalibrated(crop)
                all_tile_results.append((tile_info, result))
                if result.anomaly_score > best_score:
                    best_score = result.anomaly_score
                    best_result = result

        # Also run full-frame detection (catches large anomalies), uncalibrated
        global_result = self._predict_base_uncalibrated(frame)
        if global_result.anomaly_score > best_score:
            best_score = global_result.anomaly_score
            best_result = global_result

        if best_result is None:
            best_result = global_result

        # Apply conformal calibration at most ONCE on the aggregated frame-level
        # max score, and only if the loaded calibration.json matches multiscale
        # topology. Never apply full-frame calibration K+1 times per tile.
        best_score, applied_calibration_raw = self._apply_topology_checked_score(best_score)

        # Merge heatmaps from all tiles into full-frame heatmap
        merged_map = self._merge_heatmaps(h, w, all_tile_results, global_result)

        logger.debug(
            "multiscale.result",
            tiles=len(all_tile_results),
            best_score=round(best_score, 3),
            global_score=round(global_result.anomaly_score, 3),
            pyramid=self._pyramid_mode,
        )

        # Model-scale evidence must never be assembled from incompatible
        # output domains.  Anchor it to the result that supplied the winning
        # legacy score and ignore tiles from any other/non-comparable space.
        merged_model_map = None
        model_output_comparable = False
        if best_result.model_output_comparable and best_result.model_output_space:
            merged_model_map = self._merge_model_heatmaps(
                h,
                w,
                all_tile_results,
                global_result,
                output_space=best_result.model_output_space,
            )
            model_output_comparable = merged_model_map is not None

        any_detection_failed = global_result.detection_failed or any(
            result.detection_failed for _tile, result in all_tile_results
        )

        replace_kwargs: dict[str, object] = {
            "anomaly_score": best_score,
            "anomaly_map": merged_map,
            "is_anomalous": best_score >= self.threshold,
            "threshold": self.threshold,
            "detection_failed": any_detection_failed,
            "model_anomaly_map": merged_model_map,
            "model_output_comparable": model_output_comparable,
        }
        if applied_calibration_raw is not None:
            replace_kwargs["raw_score"] = applied_calibration_raw

        return replace(best_result, **replace_kwargs)

    def _generate_tiles(
        self, frame_h: int, frame_w: int,
        tile_size: int | None = None, stride: int | None = None,
    ) -> list[_TileInfo]:
        """Generate sliding window tile coordinates covering the frame.

        Tiles that would extend beyond the frame edge are clamped so they
        stay within bounds (the last tile in each row/column may overlap
        more with its neighbor).
        """
        ts = tile_size or self._tile_size
        st = stride or self._stride
        tiles = []
        y = 0
        while y < frame_h:
            tile_h = min(ts, frame_h - y)
            # If remaining height is too small, extend tile upward
            if tile_h < ts and y > 0:
                y = max(0, frame_h - ts)
                tile_h = frame_h - y

            x = 0
            while x < frame_w:
                tile_w = min(ts, frame_w - x)
                if tile_w < ts and x > 0:
                    x = max(0, frame_w - ts)
                    tile_w = frame_w - x

                tiles.append(_TileInfo(x=x, y=y, w=tile_w, h=tile_h))

                if x + tile_w >= frame_w:
                    break
                x += st

            if y + tile_h >= frame_h:
                break
            y += st

        return tiles

    def _merge_heatmaps(
        self,
        frame_h: int,
        frame_w: int,
        tile_results: list[tuple[_TileInfo, AnomalyResult]],
        global_result: AnomalyResult,
    ) -> np.ndarray | None:
        """Merge tile heatmaps into a single full-frame heatmap.

        Each tile's anomaly_map is resized to its tile dimensions and
        placed at its position in the output. Overlapping regions use
        the maximum value. The global full-frame heatmap is also blended in.
        """
        merged = np.zeros((frame_h, frame_w), dtype=np.float32)
        has_any_map = False

        for tile_info, result in tile_results:
            if result.anomaly_map is None:
                continue
            has_any_map = True
            # Resize tile heatmap from model size to tile dimensions
            tile_map = cv2.resize(
                result.anomaly_map.astype(np.float32),
                (tile_info.w, tile_info.h),
                interpolation=cv2.INTER_LINEAR,
            )
            # Place into merged map, taking max at overlaps
            region = merged[
                tile_info.y : tile_info.y + tile_info.h,
                tile_info.x : tile_info.x + tile_info.w,
            ]
            np.maximum(region, tile_map, out=region)

        # Blend global heatmap (resized to full frame)
        if global_result.anomaly_map is not None:
            has_any_map = True
            global_map = cv2.resize(
                global_result.anomaly_map.astype(np.float32),
                (frame_w, frame_h),
                interpolation=cv2.INTER_LINEAR,
            )
            np.maximum(merged, global_map, out=merged)

        if not has_any_map:
            return None

        # NMS: suppress overlapping anomaly peaks across pyramid levels.
        # Extract connected regions above threshold, suppress lower-scoring
        # regions that overlap significantly with higher-scoring ones.
        if self._pyramid_mode:
            merged = self._nms_suppress(merged)

        return merged

    def _merge_model_heatmaps(
        self,
        frame_h: int,
        frame_w: int,
        tile_results: list[tuple[_TileInfo, AnomalyResult]],
        global_result: AnomalyResult,
        *,
        output_space: str,
    ) -> np.ndarray | None:
        """Merge only comparable model maps from one stable output space.

        Unlike the legacy visualization heatmap, this map deliberately skips
        score-threshold NMS: its numeric values must remain in the inferencer's
        calibration domain for downstream cross-frame evidence.
        """
        merged = np.zeros((frame_h, frame_w), dtype=np.float32)
        has_valid_map = False

        def _accepted(result: AnomalyResult) -> bool:
            return (
                not result.detection_failed
                and result.model_output_comparable
                and result.model_output_space == output_space
                and result.model_anomaly_map is not None
                and np.all(np.isfinite(result.model_anomaly_map))
            )

        # A zero-filled hole is not a low model score.  Requiring complete
        # coverage prevents failed/incompatible tiles from manufacturing a high
        # ROI-vs-context delta in downstream candidate evidence.
        all_results = [result for _tile, result in tile_results]
        all_results.append(global_result)
        if not all(_accepted(result) for result in all_results):
            return None

        for tile_info, result in tile_results:
            if not _accepted(result):
                continue
            has_valid_map = True
            tile_map = cv2.resize(
                result.model_anomaly_map.astype(np.float32),
                (tile_info.w, tile_info.h),
                interpolation=cv2.INTER_LINEAR,
            )
            region = merged[
                tile_info.y : tile_info.y + tile_info.h,
                tile_info.x : tile_info.x + tile_info.w,
            ]
            np.maximum(region, tile_map, out=region)

        if _accepted(global_result):
            has_valid_map = True
            global_map = cv2.resize(
                global_result.model_anomaly_map.astype(np.float32),
                (frame_w, frame_h),
                interpolation=cv2.INTER_LINEAR,
            )
            np.maximum(merged, global_map, out=merged)

        return merged if has_valid_map else None

    def _nms_suppress(
        self, heatmap: np.ndarray, iou_threshold: float = 0.5
    ) -> np.ndarray:
        """Non-Maximum Suppression on heatmap anomaly regions.

        Extracts connected components above the detection threshold,
        computes bounding boxes, and suppresses lower-scoring overlapping
        regions — keeping only the strongest detection per spatial area.
        """
        binary = (heatmap >= self.threshold).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)

        if num_labels <= 2:
            return heatmap  # 0 or 1 region — nothing to suppress

        # Collect regions with their max scores
        regions: list[tuple[float, int, int, int, int, int]] = []  # (score, label, x, y, w, h)
        for i in range(1, num_labels):  # skip background (0)
            x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], \
                stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            mask = labels[y:y+h, x:x+w] == i
            region_score = float(heatmap[y:y+h, x:x+w][mask].max())
            regions.append((region_score, i, x, y, w, h))

        # Sort by score descending
        regions.sort(key=lambda r: r[0], reverse=True)

        suppressed = set()
        for idx, (score_a, label_a, x_a, y_a, w_a, h_a) in enumerate(regions):
            if label_a in suppressed:
                continue
            for jdx in range(idx + 1, len(regions)):
                score_b, label_b, x_b, y_b, w_b, h_b = regions[jdx]
                if label_b in suppressed:
                    continue
                # Compute IoU of bounding boxes
                ix = max(0, min(x_a + w_a, x_b + w_b) - max(x_a, x_b))
                iy = max(0, min(y_a + h_a, y_b + h_b) - max(y_a, y_b))
                intersection = ix * iy
                union = w_a * h_a + w_b * h_b - intersection
                iou = intersection / max(union, 1)
                if iou >= iou_threshold:
                    suppressed.add(label_b)

        # Zero out suppressed regions
        if suppressed:
            for label_id in suppressed:
                heatmap[labels == label_id] = 0.0

        return heatmap
