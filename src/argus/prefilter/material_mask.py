"""Route source-pixel detections using a frozen glass segmentation."""

from __future__ import annotations

import hashlib
import math
from numbers import Integral, Real

import cv2
import numpy as np


def _one_surface(crop: np.ndarray, *, hole_size: int = 0) -> bool:
    """Require a connected patch. Distinguish clipped edges from enclosed holes."""
    if crop.all():
        return True
    if cv2.connectedComponents(crop, connectivity=4)[0] != 2:
        return False
    h, w = crop.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats(1 - crop, connectivity=4)
    for x, y, width, height, _area in stats[1:]:
        if x and y and x + width < w and y + height < h and max(width, height) > hole_size:
            return False
    return True


class MaterialGlassMask:
    """Glass review scope for a single camera view at one exact resolution.

    The original binary mask is preserved, including holes. Component IDs
    are local to this map. Diagonally touching pixels do not join panes.
    """

    def __init__(self, camera_id: str, mask: np.ndarray, *, coarse_mask: np.ndarray | None = None):
        if not isinstance(camera_id, str) or not 1 <= len(camera_id.strip()) <= 128:
            raise ValueError("invalid camera ID")
        if (
            not isinstance(mask, np.ndarray)
            or mask.ndim != 2
            or mask.dtype != np.bool_
            or min(mask.shape) == 0
        ):
            raise ValueError("expected a nonempty two-dimensional bool array")
        self.camera_id = camera_id.strip()
        self.reference_size = mask.shape[::-1]
        # Immutable backing bytes keep saved evidence and routing in sync
        # even if the caller reuses its inference buffer.
        pixels = mask.astype(np.uint8).tobytes(order="C")
        self._mask = np.frombuffer(pixels, dtype=np.bool_).reshape(mask.shape)
        self._digest = hashlib.sha256(pixels).hexdigest()
        self._pixels = int(np.count_nonzero(self._mask))
        self._coarse = None
        if coarse_mask is not None:
            if (
                not isinstance(coarse_mask, np.ndarray)
                or coarse_mask.shape != mask.shape
                or coarse_mask.dtype != np.bool_
            ):
                raise ValueError("expected a matching boolean DMS mask")
            self._coarse = (
                self._mask
                if coarse_mask is mask
                else np.frombuffer(coarse_mask.tobytes(), dtype=np.bool_).reshape(mask.shape)
            )
        # SAUF assigns component IDs in row-major order.
        count, self._labels = cv2.connectedComponentsWithAlgorithm(
            self._mask.view(np.uint8), 4, cv2.CV_32S, cv2.CCL_SAUF
        )
        self.component_count = count - 1

    @property
    def mask(self) -> np.ndarray:
        return self._mask.view()

    @property
    def coarse_mask(self) -> np.ndarray | None:
        """Original, immutable material vote for reproducible paired replay."""
        return None if self._coarse is None else self._coarse.view()

    def model_dump(self, *, mode: str = "json") -> dict:
        """Compact metadata. The checksum covers C-order 0/1 bytes, not a PNG."""
        metadata = {
            "kind": "material_mask",
            "camera_id": self.camera_id,
            "reference_size": list(self.reference_size),
            "glass_pixels": self._pixels,
            "component_count": self.component_count,
            "mask_sha256": self._digest,
        }
        if self._coarse is not None:
            metadata["coarse_mask_sha256"] = hashlib.sha256(self._coarse).hexdigest()
        return metadata

    def region_id(self, box, frame_shape) -> str | None:
        """Require a one-pixel guard around every pixel touched by the box."""
        return self._component(box, frame_shape, margin=1)

    def contains(self, box, frame_shape) -> bool:
        return self.region_id(box, frame_shape) is not None

    def route(self, box, frame_shape) -> dict:
        """One material decision per localized observation, independent of channel.

        Preserve both masks. A disputed edge can invite optical review, but
        never inherits the strict pane's authority or becomes an exclusion.
        """
        unknown = dict(
            material="unknown",
            panel=None,
            rim=None,
            boundary=None,
            fine=None,
            coarse=None,
            bbox=None,
        )
        if (
            not isinstance(box, (tuple, list))
            or len(box) != 4
            or not all(isinstance(v, Integral) and not isinstance(v, bool) for v in box)
            or not isinstance(frame_shape, (tuple, list))
            or tuple(frame_shape[:2]) != self._mask.shape
        ):
            return unknown
        x, y, r, b = map(int, box)
        if not (0 <= x < r <= self.reference_size[0] and 0 <= y < b <= self.reference_size[1]):
            return unknown
        fine = float(self._mask[y:b, x:r].mean())
        coarse = float(self._coarse[y:b, x:r].mean()) if self._coarse is not None else None
        panel = self.region_id(box, frame_shape)
        rim = None if panel else self.interior_id(box, frame_shape)
        boundary = None
        if not panel and not rim and fine >= 0.50 and coarse == 1.0:
            boundary = self.history_boundary_id(box, frame_shape)
        material = "ordinary"
        if panel and coarse in (None, 1.0):
            material = "glass"
        elif fine or coarse:
            material = "boundary"
        return dict(
            material=material,
            panel=panel,
            rim=rim,
            boundary=boundary,
            fine=fine,
            coarse=coarse,
            bbox=[x, y, r, b],
        )

    def route_alert(self, alert, frame_shape):
        """Include object geometry and SSIM support; unlocalized heads fail open."""
        boxes = alert.get("boxes")
        boxes = list(boxes) if isinstance(boxes, list) else []
        objects = alert.get("objects")
        if isinstance(objects, list):
            for obj in objects:
                if (
                    isinstance(obj, dict)
                    and obj.get("bbox") is not None
                    and obj["bbox"] not in boxes
                ):
                    boxes.append(obj["bbox"])
        support = alert.get("map_support")
        if (
            isinstance(support, dict)
            and support.get("bbox") is not None
            and support["bbox"] not in boxes
        ):
            boxes.append(support["bbox"])
        return [self.route(b, frame_shape) for b in boxes or [None]]

    def interior_id(self, box, frame_shape) -> str | None:
        """For historical lighting evidence only, drop the guard but keep the full box."""
        return self._component(box, frame_shape, margin=0)

    def history_boundary_id(self, box, frame_shape) -> str | None:
        """Additional scope for recurring highlights only. Never dilate the routing mask.

        The original DMS vote must support the entire central half of the box.
        Allow two model cells of uncertainty at its perimeter. Refinement may
        trim a bright edge but must reach within one model cell of the centre.
        """
        if self._coarse is None:
            return None
        bounds = self._bounds(box, frame_shape, margin=0)
        if bounds is None:
            return None
        from argus.prefilter.dms_material import MODEL_LONG_SIDE

        left, top, right, bottom = bounds
        roi = np.s_[top:bottom, left:right]
        coarse = self._coarse[roi].view(np.uint8)
        fine = self._mask[roi].view(np.uint8)
        h, w = coarse.shape
        core = coarse[h // 4 : h - h // 4, w // 4 : w - w // 4]
        cell = max(self.reference_size) / MODEL_LONG_SIDE
        # The contour and the working-grid edge are sampled separately.
        # Check one cell in each direction to allow for rounding on both.
        dy = max(0, math.floor(h / 2 - cell))
        dx = max(0, math.floor(w / 2 - cell))
        centre = fine[dy : h - dy, dx : w - dx]
        if not core.all() or not centre.any() or fine.all():
            return None
        if not (fine[0].any() or fine[-1].any() or fine[:, 0].any() or fine[:, -1].any()):
            return None
        # A single resampled cell may disappear during refinement. Never
        # bridge a hole shared by both masks or two disconnected patches.
        hole_size = math.ceil(cell) if coarse.all() else 0
        if not _one_surface(fine, hole_size=hole_size) or not _one_surface(coarse):
            return None
        if not coarse.all():
            distance = cv2.distanceTransform(1 - coarse, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            if distance.max() > 2 * cell:
                return None
        return f"glass-{self._labels[roi].max()}"

    def _component(self, box, frame_shape, *, margin: int) -> str | None:
        bounds = self._bounds(box, frame_shape, margin=margin)
        if bounds is None:
            return None
        left, top, right, bottom = bounds
        labels = self._labels[top:bottom, left:right]
        component = int(labels[0, 0])
        if not component or not np.all(labels == component):
            return None
        return f"glass-{component}"

    def _bounds(self, box, frame_shape, *, margin: int) -> tuple[int, int, int, int] | None:
        try:
            h, w = frame_shape[:2]
            x, y, u, v = box
        except (TypeError, ValueError, KeyError, IndexError):
            return None
        if not all(isinstance(n, Integral) and not isinstance(n, bool) for n in (h, w)):
            return None
        if (w, h) != self.reference_size or not self.component_count:
            return None
        if not all(isinstance(n, Real) and not isinstance(n, bool) for n in (x, y, u, v)):
            return None
        if not (0 <= x < u <= w and 0 <= y < v <= h):
            return None
        if not margin and min(u - x, v - y) <= 4:
            return None
        left, top = math.floor(x) - margin, math.floor(y) - margin
        right, bottom = math.ceil(u) + margin, math.ceil(v) + margin
        if left < 0 or top < 0 or right > w or bottom > h:
            return None
        return left, top, right, bottom
