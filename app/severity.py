"""Severity from mask size.

severity = mask area / frame area of the largest instance, compared with per-class thresholds. The thresholds are the
tertiles (33rd / 67th percentile) of instance areas in the *training split*, written by ``data_prep.build_dataset``
to ``app/severity_thresholds.json``: a third of training potholes are minor, a third moderate, a third severe.
"""

from __future__ import annotations

import json
from pathlib import Path

LEVELS = ("minor", "moderate", "severe")
RANK = {name: i for i, name in enumerate(LEVELS)}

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

    def info(self) -> dict:
        return {"levels": list(LEVELS), "thresholds": self.thresholds, "source": self.source,
                "rule": "area of the largest mask / frame area; minor <= minor_max < moderate <= moderate_max < severe"}
