from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


def angle_degrees(a: Point, b: Point, c: Point) -> float:
    """Return the smaller angle ABC in degrees."""
    ba = (a.x - b.x, a.y - b.y)
    bc = (c.x - b.x, c.y - b.y)

    norm_ba = math.hypot(*ba)
    norm_bc = math.hypot(*bc)
    if norm_ba < 1e-9 or norm_bc < 1e-9:
        return float("nan")

    cosine = (ba[0] * bc[0] + ba[1] * bc[1]) / (norm_ba * norm_bc)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def absolute_segment_tilt_from_vertical(top: Point, bottom: Point) -> float:
    """Absolute segment tilt in degrees relative to image vertical."""
    dx = top.x - bottom.x
    dy = top.y - bottom.y
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return float("nan")
    return abs(math.degrees(math.atan2(dx, -dy)))
