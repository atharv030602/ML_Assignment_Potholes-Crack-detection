"""Distances on the Earth's surface and the duplicate radius."""

from __future__ import annotations

import math

EARTH_RADIUS_M = 6_371_008.8


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, a)))


def bbox(lat: float, lon: float, radius_m: float) -> tuple[float, float, float, float]:
    """Lat/lon box that contains the circle; used to pre-filter rows before the exact distance."""
    dlat = math.degrees(radius_m / EARTH_RADIUS_M)
    dlon = dlat / max(math.cos(math.radians(lat)), 1e-6)
    return lat - dlat, lat + dlat, lon - dlon, lon + dlon


def dedup_radius(base_m: float, accuracy_m: float | None, cap_m: float) -> float:
    """Phone GPS wanders by its reported accuracy, so a defect re-seen from a few metres away must still match.
    The cap stops a poor fix (e.g. 80 m indoors) from swallowing every defect on the street."""
    acc = accuracy_m if accuracy_m and accuracy_m > 0 else 0.0
    return min(max(base_m, acc), max(cap_m, base_m))
