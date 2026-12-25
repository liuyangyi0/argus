"""Opt-in glass review polygons for one registered camera view.

Coordinates use frame edges: (0, 0) is top left and (1, 1) bottom right.
A pane must be convex so testing all four corners proves containment of
the *entire* box. Keep boundaries and ambiguous boxes on the ordinary path.
"""

from __future__ import annotations

from numbers import Integral, Real
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

_Coord = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
_Point = tuple[_Coord, _Coord]
_Size = Annotated[int, Field(gt=0)]
_EPS = 1e-9


def _side(a: _Point, b: _Point, p: _Point) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


class GlassPane(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, str_strip_whitespace=True)
    id: str = Field(min_length=1, max_length=64)
    polygon: tuple[_Point, ...] = Field(min_length=3, max_length=64)

    @field_validator("polygon")
    @classmethod
    def _convex(cls, points: tuple[_Point, ...]) -> tuple[_Point, ...]:
        # Checking all vertices against each edge also rejects self-crossing stars.
        if _side(*points[:3]) < 0:
            points = points[::-1]
        for i, a in enumerate(points):
            j = (i + 1) % len(points)
            for k, p in enumerate(points):
                if k not in (i, j) and _side(a, points[j], p) <= _EPS:
                    raise ValueError("glass pane must be a strictly convex, simple polygon")
        return points

    def encloses(self, corners: tuple[_Point, ...]) -> bool:
        return all(
            _side(self.polygon[i - 1], b, p) > _EPS
            for i, b in enumerate(self.polygon)
            for p in corners
        )


class GlassRegions(BaseModel):
    """A map belongs to the named camera and must match its current view."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, str_strip_whitespace=True)
    version: int = Field(ge=1, le=1)
    camera_id: str = Field(min_length=1, max_length=128)
    reference_size: tuple[_Size, _Size]
    regions: tuple[GlassPane, ...] = Field(min_length=1, max_length=64)

    @field_validator("regions")
    @classmethod
    def _unique(cls, regions: tuple[GlassPane, ...]) -> tuple[GlassPane, ...]:
        if len({r.id for r in regions}) != len(regions):
            raise ValueError("duplicate glass pane ID")
        return regions

    @classmethod
    def load(cls, path: str | Path, *, camera_id: str | None = None) -> GlassRegions:
        """Pass the physical camera ID when binding the map to a stream."""
        result = cls.model_validate_json(Path(path).read_text(encoding="utf-8-sig"))
        if camera_id is not None and result.camera_id != camera_id:
            raise ValueError("glass regions belong to another camera")
        return result

    def region_id(self, box, frame_shape) -> str | None:
        """Return the containing pane ID for a source-pixel xyxy box, if unambiguous."""
        try:
            h, w = frame_shape[:2]
            left, top, right, bottom = box
        except (TypeError, ValueError, KeyError):
            return None
        if not all(isinstance(v, Integral) and not isinstance(v, bool) and v > 0 for v in (h, w)):
            return None
        rw, rh = self.reference_size
        if w * rh != h * rw:
            return None
        if not all(
            isinstance(v, Real) and not isinstance(v, bool) for v in (left, top, right, bottom)
        ):
            return None
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            return None
        corners = tuple((x / w, y / h) for x in (left, right) for y in (top, bottom))
        match = None
        for pane in self.regions:
            if pane.encloses(corners):
                if match is not None:
                    return None
                match = pane.id
        return match

    def contains(self, box, frame_shape) -> bool:
        return self.region_id(box, frame_shape) is not None

    def interior_id(self, box, frame_shape) -> str | None:
        """For multi-light evidence only, allow the outer sampling cell at a rim.

        Pane vertices come from a 960-wide working image. Do not relax a
        tiny box, a broadly straddling object or the ordinary glass review.
        """
        h, w = frame_shape[:2]
        x, y, u, v = box
        cell = max(w, h) / 960
        if not (0 <= x < u <= w and 0 <= y < v <= h and min(u - x, v - y) > 4 * cell):
            return None
        return self.region_id((x + cell, y + cell, u - cell, v - cell), frame_shape)
