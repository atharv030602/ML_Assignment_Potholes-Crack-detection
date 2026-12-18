"""Severity from mask size.

severity = mask area / frame area, compared with per-class thresholds. The thresholds are the tertiles (33rd / 67th
percentile) of instance areas in the *training split*, written by ``data_prep.build_dataset`` to
``app/severity_thresholds.json``: a third of training potholes are minor, a third moderate, a third severe.

Which area counts:
* **pothole**: each pothole on its own (a report takes the largest one). One deep hole is what damages a wheel.
* **crack**: all cracks in the frame together (the union of their masks, so overlapping pieces of one crack are not
  counted twice). A web of many small cracks is one badly damaged patch of road, even if no single crack is large.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LEVELS = ("minor", "moderate", "severe")
RANK = {name: i for i, name in enumerate(LEVELS)}
COMBINED = ("crack",)  # classes whose severity uses all instances in the frame together

# Used only until the thresholds file from the training run is present.
DEFAULTS = {
    "pothole": {"minor_max": 0.02, "moderate_max": 0.08},
    "crack": {"minor_max": 0.01, "moderate_max": 0.04},
}


class Severity:
    def __init__(self, path: Path):
        self.path = path
        self.thresholds = {k: dict(v) for k, v in DEFAULTS.items()}
        self.source = "defaults (thresholds file not found)"
        if path.exists():
            data = json.loads(path.read_text())
            for cls, t in data.items():
                if isinstance(t, dict) and "minor_max" in t and "moderate_max" in t:
                    self.thresholds[cls] = {"minor_max": float(t["minor_max"]), "moderate_max": float(t["moderate_max"])}
            self.source = f"{path.name} (training-split tertiles)"

    def classify(self, cls: str, area_frac: float) -> str:
        t = self.thresholds.get(cls) or DEFAULTS["pothole"]
        if area_frac <= t["minor_max"]:
            return "minor"
        if area_frac <= t["moderate_max"]:
            return "moderate"
        return "severe"

    def class_areas(self, dets) -> dict[str, float]:
        """Area (share of the frame) that decides each class's severity: the union of all crack masks, the largest
        pothole mask."""
        areas = {}
        for name in dict.fromkeys(d.name for d in dets):
            same = [d for d in dets if d.name == name]
            if name in COMBINED and len(same) > 1:
                union = np.zeros(same[0].mask.shape, bool)
                for d in same:
                    union |= d.mask.astype(bool)
                areas[name] = float(union.mean())
            else:
                areas[name] = max(d.area_frac for d in same)
        return areas

    def for_frame(self, dets) -> list[str]:
        """Severity of each detection: a pothole by its own mask, a crack by all cracks in the frame together."""
        areas = self.class_areas(dets)
        return [self.classify(d.name, areas[d.name] if d.name in COMBINED else d.area_frac) for d in dets]

    def info(self) -> dict:
        return {"levels": list(LEVELS), "thresholds": self.thresholds, "source": self.source,
                "combined": list(COMBINED),
                "rule": "mask area / frame area: each pothole on its own; all cracks in the frame together (union of "
                        "their masks). minor <= minor_max < moderate <= moderate_max < severe"}
