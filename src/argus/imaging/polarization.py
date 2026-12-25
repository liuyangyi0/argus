"""DoFP (Division-of-Focal-Plane) polarization processing.

Uses the ``polanalyser`` library when available.  If the library is not
installed the processor falls back to passthrough mode: the raw frame is
returned as the deglared image and DoLP / AoLP / Stokes are zeroed out.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import structlog

logger = structlog.get_logger()

# ---------------------------------------------------------------------------
# Optional dependency
# ---------------------------------------------------------------------------
try:
    import polanalyser as pa  # type: ignore[import-untyped]

    _HAS_POLANALYSER = True
except ImportError:
    _HAS_POLANALYSER = False
    logger.warning(
        "polanalyser not installed — polarization processing disabled, "
        "falling back to passthrough mode"
    )


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class PolarizationResult:
    """Output of a single polarization processing pass.

    Attributes:
        deglared: Specular-reflection-suppressed intensity image (H x W x C or H x W).
        dolp: Degree of Linear Polarization map, range [0, 1].
        aolp: Angle of Linear Polarization map, range [0, pi].
        stokes: Stokes vector stack [S0, S1, S2] with shape (3, H, W).
        specular_mask: Binary mask where DoLP exceeds the configured threshold.
    """

    deglared: np.ndarray
    dolp: np.ndarray
    aolp: np.ndarray
    stokes: np.ndarray
    specular_mask: np.ndarray


# ---------------------------------------------------------------------------
# Processor
# ---------------------------------------------------------------------------
class PolarizationProcessor:
    """Process raw DoFP polarization mosaic frames.

    Parameters:
        deglare_method: ``"stokes"`` uses ``I_diffuse = 0.5 * S0 * (1 - DoLP)``.
            ``"min_intensity"`` uses ``min(I_0, I_45, I_90, I_135)``.
        dolp_threshold: DoLP value above which a pixel is considered specular.
    """

    def __init__(
        self,
        deglare_method: Literal["stokes", "min_intensity"] = "stokes",
        dolp_threshold: float = 0.3,
    ) -> None:
        if deglare_method not in ("stokes", "min_intensity"):
            raise ValueError(
                f"Unknown deglare_method '{deglare_method}'; "
                "expected 'stokes' or 'min_intensity'"
            )
        self.deglare_method = deglare_method
        self.dolp_threshold = dolp_threshold
        logger.info(
            "polarization_processor.init",
            deglare_method=deglare_method,
            dolp_threshold=dolp_threshold,
            has_polanalyser=_HAS_POLANALYSER,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def process(self, raw_frame: np.ndarray) -> PolarizationResult:
        """Demosaic a DoFP frame and compute polarization parameters.

        Args:
            raw_frame: Raw Bayer-like polarization mosaic (H x W) or
                pre-demosaicked 4-channel image (H x W x 4).

        Returns:
            A :class:`PolarizationResult` with deglared image, DoLP, AoLP,
            Stokes vector, and specular mask.
        """
        if not _HAS_POLANALYSER:
            return self._passthrough(raw_frame)

        if raw_frame.size == 0:
            h, w = raw_frame.shape[:2] if raw_frame.ndim >= 2 else (0, 0)
            return PolarizationResult(
                deglared=np.zeros((h, w), dtype=np.uint8),
                dolp=np.zeros((h, w), dtype=np.float32),
                aolp=np.zeros((h, w), dtype=np.float32),
                stokes=np.zeros((3, h, w), dtype=np.float32),
                specular_mask=np.zeros((h, w), dtype=np.uint8),
            )

        # --- demosaic ------------------------------------------------
        if raw_frame.ndim == 2:
            channels = pa.demosaicing(raw_frame)  # (4, H, W) or (H, W, 4)
            # Normalise to (H, W, 4)
            if channels.ndim == 3 and channels.shape[0] == 4:
                channels = np.moveaxis(channels, 0, -1)
        elif raw_frame.ndim == 3 and raw_frame.shape[-1] == 4:
            channels = raw_frame
        else:
            logger.warning(
                "polarization.unexpected_shape",
                shape=raw_frame.shape,
            )
            return self._passthrough(raw_frame)

        # channels shape: (H, W, 4)  —  [I_0, I_45, I_90, I_135]
        i0 = channels[..., 0].astype(np.float64)
        i45 = channels[..., 1].astype(np.float64)
        i90 = channels[..., 2].astype(np.float64)
        i135 = channels[..., 3].astype(np.float64)

        # --- Stokes parameters ----------------------------------------
        s0 = 0.5 * (i0 + i45 + i90 + i135)
        s1 = i0 - i90
        s2 = i45 - i135
        stokes = np.stack([s0, s1, s2], axis=0)  # (3, H, W)

        # --- DoLP / AoLP ---------------------------------------------
        dolp = np.zeros_like(s0)
        nonzero = np.isfinite(s0) & (s0 > 0)
        dolp[nonzero] = np.sqrt(s1[nonzero] ** 2 + s2[nonzero] ** 2) / s0[nonzero]
        dolp = np.clip(np.nan_to_num(dolp, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

        aolp = 0.5 * np.arctan2(s2, s1)  # range [-pi/2, pi/2]
        aolp = np.nan_to_num(aolp, nan=0.0, posinf=0.0, neginf=0.0) % np.pi  # map to [0, pi]

        # --- deglare --------------------------------------------------
        if self.deglare_method == "stokes":
            deglared = self._deglare_stokes(s0, dolp)
        else:
            deglared = self._deglare_min_intensity(channels)

        deglared_u8 = self._deglared_to_uint8(deglared, channels)
        specular_mask = (dolp >= self.dolp_threshold).astype(np.uint8)

        return PolarizationResult(
            deglared=deglared_u8,
            dolp=dolp.astype(np.float32),
            aolp=aolp.astype(np.float32),
            stokes=stokes.astype(np.float32),
            specular_mask=specular_mask,
        )

    # ------------------------------------------------------------------
    # Deglare strategies
    # ------------------------------------------------------------------
    @staticmethod
    def _deglare_stokes(s0: np.ndarray, dolp: np.ndarray) -> np.ndarray:
        """Remove specular component via Stokes decomposition.

        ``I_diffuse = 0.5 * S0 * (1 - DoLP)`` (scaled to match per-channel
        intensity: for uniform unpolarized input ``I_0=I_45=I_90=I_135=v``,
        ``S0 = 2v`` and ``DoLP = 0``, yielding ``v``).
        """
        return 0.5 * s0 * (1.0 - dolp)

    @staticmethod
    def _deglare_min_intensity(channels: np.ndarray) -> np.ndarray:
        """Remove specular component via minimum-intensity estimate.

        ``I_diffuse = min(I_0, I_45, I_90, I_135)`` (for uniform unpolarized
        input ``I_0=I_45=I_90=I_135=v``, yielding ``v``).
        """
        if channels.size == 0 or channels.shape[-1] == 0:
            return np.zeros(channels.shape[:2], dtype=np.float64)
        return np.min(channels.astype(np.float64), axis=-1)

    @staticmethod
    def _deglared_to_uint8(deglared: np.ndarray, channels: np.ndarray) -> np.ndarray:
        """Scale and clip diffuse intensity to ``uint8`` without wraparound."""
        if deglared.size == 0:
            return np.zeros(deglared.shape, dtype=np.uint8)

        dtype = channels.dtype
        if dtype == np.uint16:
            scaled = np.nan_to_num(
                deglared, nan=0.0, posinf=65535.0, neginf=0.0,
            ) / 257.0
        elif np.issubdtype(dtype, np.floating):
            ch_f = channels.astype(np.float64, copy=False)
            finite_ch = ch_f[np.isfinite(ch_f)]
            is_unit_range = (
                finite_ch.size > 0
                and float(finite_ch.min()) >= 0.0
                and float(finite_ch.max()) <= 1.0
            )
            scaled = np.nan_to_num(
                deglared,
                nan=0.0,
                posinf=1.0 if is_unit_range else 255.0,
                neginf=0.0,
            )
            if is_unit_range:
                scaled = scaled * 255.0
        else:
            scaled = np.nan_to_num(deglared, nan=0.0, posinf=255.0, neginf=0.0)

        return np.rint(np.clip(scaled, 0.0, 255.0)).astype(np.uint8)

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------
    @staticmethod
    def _passthrough(raw_frame: np.ndarray) -> PolarizationResult:
        """Return a no-op result when polanalyser is unavailable."""
        h, w = raw_frame.shape[:2]
        return PolarizationResult(
            deglared=raw_frame,
            dolp=np.zeros((h, w), dtype=np.float32),
            aolp=np.zeros((h, w), dtype=np.float32),
            stokes=np.zeros((3, h, w), dtype=np.float32),
            specular_mask=np.zeros((h, w), dtype=np.uint8),
        )
