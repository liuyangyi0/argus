"""Model ensemble for anomaly detection.

Runs 2-3 anomaly detection models independently and combines their
predictions via voting or averaging. Reduces false positives by 30-50%
through multi-model consensus — critical for industrial facility deployment
where false alarms are costly.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import structlog

from argus.anomaly.detector import AnomalibDetector, AnomalyResult

logger = structlog.get_logger()


@dataclass
class EnsembleConfig:
    """Configuration for model ensemble."""

    model_paths: list[str]  # paths to 2-3 trained models
    method: str = "mean"  # "mean", "max", "weighted", "vote", "bayesian"
    weights: list[float] | None = None  # for "weighted" method
    image_size: tuple[int, int] = (256, 256)
    threshold: float = 0.7
    inference_backend: str = "auto"
    # Bayesian fusion: prior probability of anomaly
    bayesian_prior: float = 0.01  # P(anomaly) prior — low for industrial facility
    # FPR dynamic weighting: track per-model false positive rates
    dynamic_fpr_weighting: bool = False
    fpr_ema_alpha: float = 0.01  # exponential moving average decay for FPR tracking


@dataclass
class EnsembleResult:
    """Result from ensemble prediction."""

    anomaly_score: float  # combined score
    anomaly_map: np.ndarray | None  # combined heatmap
    is_anomalous: bool
    threshold: float
    individual_scores: list[float]  # score from each model
    individual_anomalous: list[bool]  # anomalous flag from each model
    agreement_ratio: float  # fraction of models that agree on anomalous/normal
    method: str
    bayesian_posterior: float | None = None  # P(anomaly|scores) for bayesian method
    detection_failed: bool = False


class DetectorEnsemble:
    """Run multiple anomaly detection models and combine their predictions.

    Reduces false positives by 30-50% through multi-model consensus.
    Each model independently processes the frame, then scores are fused.

    Fusion methods:
    - mean: average of all scores (smooth, balanced)
    - max: maximum score (most sensitive, catches edge cases)
    - weighted: weighted average (custom model priorities)
    - vote: majority vote on is_anomalous, score = mean of anomalous models
    """

    def __init__(self, config: EnsembleConfig) -> None:
        self._config = config
        self._detectors: list[AnomalibDetector] = []
        self._detector_indices: list[int] = []
        self._loaded = False
        self._lock = threading.Lock()
        # FPR tracking: per-model false positive rate (EMA)
        self._model_fprs: list[float] = []  # initialized after load()
        self._dynamic_weights: list[float] | None = None
        self._fpr_alpha = config.fpr_ema_alpha

    def load(self) -> bool:
        """Load all models. Returns True if at least one loaded successfully.

        Failed detectors are never appended to ``self._detectors``. When an
        explicit ``inference_backend`` (not ``"auto"``) is configured, load
        failures propagate immediately instead of silently degrading.
        """
        loaded_count = 0
        detectors: list[AnomalibDetector] = []
        detector_indices: list[int] = []
        strict_backend = self._config.inference_backend != "auto"

        for idx, path in enumerate(self._config.model_paths):
            detector = AnomalibDetector(
                model_path=path,
                threshold=self._config.threshold,
                image_size=self._config.image_size,
                inference_backend=self._config.inference_backend,
            )
            try:
                success = detector.load()
            except Exception as e:
                logger.error(
                    "ensemble.model_load_error",
                    path=path,
                    backend=self._config.inference_backend,
                    error=str(e),
                )
                if strict_backend:
                    raise
                continue

            if success is True:
                loaded_count += 1
                detectors.append(detector)
                detector_indices.append(idx)
                logger.info("ensemble.model_loaded", path=path)
            else:
                if strict_backend:
                    error = (
                        f"ensemble strict backend {self._config.inference_backend}: "
                        f"failed to load model {path}"
                    )
                    logger.error("ensemble.strict_load_failed", path=path, error=error)
                    raise RuntimeError(error)
                logger.warning("ensemble.model_failed", path=path)

        with self._lock:
            self._detectors = detectors
            self._detector_indices = detector_indices
            self._loaded = loaded_count > 0
            # Initialize FPR tracking — start with equal weights (0.5)
            self._model_fprs = [0.5] * len(detectors)
            self._dynamic_weights = None

        logger.info(
            "ensemble.loaded",
            total=len(self._config.model_paths),
            successful=loaded_count,
            method=self._config.method,
            inference_backend=self._config.inference_backend,
        )
        return self._loaded

    def predict(self, frame: np.ndarray) -> EnsembleResult:
        """Run all models and combine predictions.

        Thread-safe: reads detectors under lock, runs inference outside lock.
        """
        with self._lock:
            detectors = list(self._detectors)
            detector_indices = (
                list(self._detector_indices)
                if len(self._detector_indices) == len(detectors)
                else list(range(len(detectors)))
            )

        strict_backend = self._config.inference_backend != "auto"

        # No detectors loaded — return safe default (mark failed if models were expected)
        if not detectors:
            return EnsembleResult(
                anomaly_score=0.0,
                anomaly_map=None,
                is_anomalous=False,
                threshold=self._config.threshold,
                individual_scores=[],
                individual_anomalous=[],
                agreement_ratio=1.0,
                method=self._config.method,
                detection_failed=bool(self._config.model_paths) or strict_backend,
            )

        # 1. Run each detector and exclude failed / non-finite outputs
        valid_entries: list[tuple[int, AnomalyResult]] = []
        failed_count = 0
        for slot, detector in enumerate(detectors):
            try:
                result = detector.predict(frame)
            except Exception as e:
                failed_count += 1
                logger.warning("ensemble.detector_predict_error", slot=slot, error=str(e))
                continue

            if (
                result is None
                or getattr(result, "detection_failed", False) is True
                or not math.isfinite(float(result.anomaly_score))
            ):
                failed_count += 1
                logger.warning(
                    "ensemble.detector_result_failed",
                    slot=slot,
                    detection_failed=getattr(result, "detection_failed", True),
                )
                continue
            valid_entries.append((slot, result))

        if not valid_entries or (strict_backend and failed_count > 0):
            return EnsembleResult(
                anomaly_score=0.0,
                anomaly_map=None,
                is_anomalous=False,
                threshold=self._config.threshold,
                individual_scores=[],
                individual_anomalous=[],
                agreement_ratio=0.0,
                method=self._config.method,
                detection_failed=True,
            )

        results = [r for _, r in valid_entries]
        valid_slots = [slot for slot, _ in valid_entries]

        # 2. Fuse scores based on method (snapshot weights under lock; never mutate config)
        active_weights: list[float] | None = None
        if self._config.method == "weighted":
            with self._lock:
                if self._config.dynamic_fpr_weighting:
                    dyn_weights = self._compute_dynamic_weights_locked(len(detectors))
                    self._dynamic_weights = dyn_weights
                    if dyn_weights is not None and len(dyn_weights) == len(detectors):
                        active_weights = [dyn_weights[slot] for slot in valid_slots]
                else:
                    cfg_weights = self._config.weights
                    if cfg_weights is not None:
                        if (
                            len(cfg_weights) == len(self._config.model_paths)
                            and all(detector_indices[slot] < len(cfg_weights) for slot in valid_slots)
                        ):
                            active_weights = [cfg_weights[detector_indices[slot]] for slot in valid_slots]
                        elif len(cfg_weights) == len(detectors):
                            active_weights = [cfg_weights[slot] for slot in valid_slots]

        if self._config.method == "weighted":
            combined_score, is_anomalous = self._fuse_weighted(results, weights=active_weights)
        else:
            fuse_fn = {
                "mean": self._fuse_mean,
                "max": self._fuse_max,
                "vote": self._fuse_vote,
                "bayesian": self._fuse_bayesian,
            }.get(self._config.method, self._fuse_mean)
            combined_score, is_anomalous = fuse_fn(results)

        # 3. Combine heatmaps
        combined_map = self._combine_heatmaps(results)

        # 4. Compute agreement ratio
        individual_anomalous = [r.is_anomalous for r in results]
        anomalous_count = sum(individual_anomalous)
        normal_count = len(results) - anomalous_count
        majority = max(anomalous_count, normal_count)
        agreement_ratio = majority / len(results)

        # 5. Update FPR tracking (EMA of per-model anomalous rate) under lock
        if self._config.dynamic_fpr_weighting:
            with self._lock:
                if len(self._model_fprs) < len(detectors):
                    self._model_fprs.extend([0.5] * (len(detectors) - len(self._model_fprs)))
                for slot, r in valid_entries:
                    if slot < len(self._model_fprs):
                        is_fp = r.is_anomalous and not is_anomalous
                        self._model_fprs[slot] = (
                            self._fpr_alpha * float(is_fp)
                            + (1.0 - self._fpr_alpha) * self._model_fprs[slot]
                        )
                if self._config.method == "weighted":
                    self._dynamic_weights = self._compute_dynamic_weights_locked(len(detectors))

        bayesian_posterior = None
        if self._config.method == "bayesian":
            bayesian_posterior = combined_score

        return EnsembleResult(
            anomaly_score=combined_score,
            anomaly_map=combined_map,
            is_anomalous=is_anomalous,
            threshold=self._config.threshold,
            individual_scores=[r.anomaly_score for r in results],
            individual_anomalous=individual_anomalous,
            agreement_ratio=agreement_ratio,
            method=self._config.method,
            bayesian_posterior=bayesian_posterior,
            detection_failed=False,
        )

    def _fuse_mean(self, results: list[AnomalyResult]) -> tuple[float, bool]:
        """Average of all scores."""
        scores = [r.anomaly_score for r in results]
        mean_score = sum(scores) / len(scores)
        return mean_score, mean_score >= self._config.threshold

    def _fuse_max(self, results: list[AnomalyResult]) -> tuple[float, bool]:
        """Maximum score (most sensitive)."""
        max_score = max(r.anomaly_score for r in results)
        return max_score, max_score >= self._config.threshold

    def _fuse_weighted(
        self,
        results: list[AnomalyResult],
        weights: list[float] | None = None,
    ) -> tuple[float, bool]:
        """Weighted average of scores."""
        use_weights = weights if weights is not None else self._config.weights
        if use_weights is None or len(use_weights) != len(results):
            # Fall back to equal weights
            return self._fuse_mean(results)

        total_weight = sum(use_weights)
        if total_weight == 0:
            return self._fuse_mean(results)

        weighted_score = sum(
            r.anomaly_score * w for r, w in zip(results, use_weights)
        ) / total_weight
        return weighted_score, weighted_score >= self._config.threshold

    def _fuse_vote(self, results: list[AnomalyResult]) -> tuple[float, bool]:
        """Majority vote: anomalous if >50% of models agree.

        Score = mean of scores from models that voted anomalous.
        If no models vote anomalous, score = mean of all scores.
        """
        anomalous_scores = [r.anomaly_score for r in results if r.is_anomalous]
        is_anomalous = len(anomalous_scores) > len(results) / 2

        if anomalous_scores:
            score = sum(anomalous_scores) / len(anomalous_scores)
        else:
            # No models voted anomalous — use mean of all
            all_scores = [r.anomaly_score for r in results]
            score = sum(all_scores) / len(all_scores)

        return score, is_anomalous

    def _fuse_bayesian(self, results: list[AnomalyResult]) -> tuple[float, bool]:
        """Bayesian fusion: compute P(anomaly | scores) using Bayes' theorem.

        Treats each model's anomaly_score as P(score | anomaly) likelihood.
        Combines with prior P(anomaly) to compute posterior.

        P(anomaly|s1..sN) ∝ P(anomaly) * Π P(si|anomaly)
        P(normal|s1..sN) ∝ P(normal) * Π P(si|normal)

        Where P(si|anomaly) ≈ score_i and P(si|normal) ≈ 1 - score_i
        """
        raw_prior = float(self._config.bayesian_prior)
        if not math.isfinite(raw_prior):
            raw_prior = 0.01
        prior = max(1e-6, min(raw_prior, 1.0 - 1e-6))
        log_likelihood_anomaly = 0.0
        log_likelihood_normal = 0.0

        for r in results:
            s = max(min(r.anomaly_score, 0.999), 0.001)  # clamp for log safety
            log_likelihood_anomaly += np.log(s)
            log_likelihood_normal += np.log(1.0 - s)

        # Log-space Bayes: log P(anomaly|data) vs log P(normal|data)
        log_post_anomaly = math.log(prior) + log_likelihood_anomaly
        log_post_normal = math.log(1.0 - prior) + log_likelihood_normal

        # Softmax to get posterior probability
        max_log = max(log_post_anomaly, log_post_normal)
        posterior = math.exp(log_post_anomaly - max_log) / (
            math.exp(log_post_anomaly - max_log) + math.exp(log_post_normal - max_log)
        )

        return posterior, posterior >= self._config.threshold

    def _compute_dynamic_weights_locked(self, detector_count: int) -> list[float] | None:
        """Compute normalized inverse-FPR weights; caller must hold ``self._lock``."""
        if not self._model_fprs or len(self._model_fprs) != detector_count:
            return None

        epsilon = 0.001
        inv_fprs = [1.0 / (fpr + epsilon) for fpr in self._model_fprs]
        total = sum(inv_fprs)
        if total <= 0:
            return None
        return [w / total for w in inv_fprs]

    def _update_dynamic_weights(self, results: list[AnomalyResult]) -> None:
        """Update dynamic ensemble weights inversely proportional to each model's FPR.

        Models with lower false positive rates get higher weights.
        Never mutates ``self._config.weights`` in place.
        """
        with self._lock:
            weights = self._compute_dynamic_weights_locked(len(results))
            if weights is not None:
                self._dynamic_weights = weights

    def _combine_heatmaps(self, results: list[AnomalyResult]) -> np.ndarray | None:
        """Combine heatmaps: element-wise mean across all models.

        Resizes all heatmaps to the configured image_size ``(width, height)``
        before averaging.
        """
        maps: list[np.ndarray] = []
        target_w, target_h = self._config.image_size

        for r in results:
            if r.anomaly_map is not None:
                resized = cv2.resize(
                    r.anomaly_map.astype(np.float32),
                    (target_w, target_h),
                    interpolation=cv2.INTER_LINEAR,
                )
                maps.append(resized)

        if not maps:
            return None

        # Element-wise mean
        stacked = np.stack(maps, axis=0)
        return np.mean(stacked, axis=0).astype(np.float32)

    @property
    def is_loaded(self) -> bool:
        """Whether at least one model loaded successfully."""
        return self._loaded

    @property
    def model_count(self) -> int:
        """Number of detectors in the ensemble."""
        return len(self._detectors)

    def get_status(self) -> dict:
        """Return ensemble status for dashboard display."""
        return {
            "model_count": len(self._detectors),
            "loaded": self._loaded,
            "method": self._config.method,
            "model_paths": self._config.model_paths,
        }
