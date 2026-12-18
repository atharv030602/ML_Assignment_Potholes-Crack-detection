"""From detections to map reports: severity, privacy blur, photo with masks, and duplicate merging.

Duplicate handling has two layers:
* **Phone** (``static/js/live.js``): a tracker follows each defect across frames and sends one report per track.
* **Server** (here): a new sighting of the same type within ``dedup_radius`` metres of an existing report is merged
  into it (sightings += 1, GPS position averaged, photo/severity upgraded if the new view is worse). This catches the
  same pothole seen again later, from another phone, or after the tracker lost it. There is no time window: a pothole
  does not move, so seeing it again tomorrow is still the same pothole.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import numpy as np

from .config import Settings
from .detector import Detection
from .geo import dedup_radius
from .images import blur_faces_and_plates, draw_detections, encode_jpeg
from .severity import RANK, Severity
from .store import Store


def public_report(r: dict) -> dict:
    return {
        "id": r["id"],
        "type": r["cls"],
        "severity": r["severity"],
        "confidence": round(r["confidence"], 3),
        "area_frac": round(r["area_frac"], 5),
        "removed": r.get("removed_at") is not None,
        "lat": round(r["lat"], 7),
        "lon": round(r["lon"], 7),
        "accuracy_m": None if r["accuracy"] is None else round(r["accuracy"], 1),
        "photo_url": f"/media/{r['photo']}",
        "photo_raw_url": f"/media/{r['photo_raw']}" if r.get("photo_raw") else None,
        "captured_at": r["captured_at"],
        "created_at": r["created_at"],
        "updated_at": r["updated_at"],
        "sightings": r["sightings"],
        "source": r["source"],
        "privacy_regions_blurred": r["blurred"],
    }


class ReportService:
    def __init__(self, store: Store, severity: Severity, settings: Settings, photos_dir: Path):
        self.store, self.severity, self.settings = store, severity, settings
        self.photos_dir = photos_dir
        photos_dir.mkdir(parents=True, exist_ok=True)

    def _save_photos(self, bgr: np.ndarray, dets: list[Detection], severities: list[str]) -> tuple[str, str, int]:
        raw, n_blurred = bgr, 0
        if self.settings.blur:
            raw, n_blurred = blur_faces_and_plates(bgr, [d.box for d in dets])
        annotated = draw_detections(raw, dets, severities)
        stem = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        (self.photos_dir / f"{stem}.jpg").write_bytes(encode_jpeg(annotated))
        (self.photos_dir / f"{stem}_raw.jpg").write_bytes(encode_jpeg(raw))
        return f"{stem}.jpg", f"{stem}_raw.jpg", n_blurred

    def submit(
        self,
        bgr: np.ndarray,
        dets: list[Detection],
        lat: float,
        lon: float,
        accuracy: float | None = None,
        captured_at: float | None = None,
        client_id: str | None = None,
        source: str = "api",
        device: str | None = None,
    ) -> list[dict]:
        """File one report per defect type in the frame.

        Severity and area: the largest pothole; for cracks, all cracks in the frame together (see severity.py). The
        confidence is the largest instance's. Returns one result per type:
        ``{"status": "created" | "merged" | "duplicate", "report": {...}}``.
        """
        if not dets:
            return []
        captured_at = captured_at or time.time()
        severities = self.severity.for_frame(dets)
        areas = self.severity.class_areas(dets)
        primary: dict[str, tuple[Detection, str, float]] = {}
        for d in dets:
            if d.name not in primary or d.area_frac > primary[d.name][0].area_frac:
                area = areas[d.name]
                primary[d.name] = (d, self.severity.classify(d.name, area), area)

        results, todo = [], {}
        for cls, ds in primary.items():
            prev = self.store.find_sighting(client_id, cls) if client_id else None
            if prev:  # the offline queue retried a report the server already has
                results.append({"status": "duplicate", "report": public_report(self.store.get_report(prev["report_id"]))})
            else:
                todo[cls] = ds
        if not todo:
            return results

        photo, photo_raw, n_blurred = self._save_photos(bgr, dets, severities)
        w_new = 1.0 / max(accuracy or 10.0, 3.0) ** 2  # inverse-variance weight of this GPS fix

        with self.store.lock:  # find-then-insert must be atomic, or two phones could create the same pothole twice
            for cls, (d, sev, area) in todo.items():
                radius = dedup_radius(self.settings.dedup_radius_m.get(cls, 10.0), accuracy,
                                      self.settings.dedup_max_radius_m)
                near = self.store.find_nearest(cls, lat, lon, radius)
                if near is None:
                    rid = self.store.insert_report(
                        cls=cls, severity=sev, confidence=d.confidence, area_frac=area, lat=lat, lon=lon,
                        accuracy=accuracy, pos_weight=w_new, photo=photo, photo_raw=photo_raw,
                        captured_at=captured_at, source=source, device=device, blurred=n_blurred,
                    )
                    status, dist = "created", None
                else:
                    rep, dist = near
                    rid, status = rep["id"], "merged"
                    w = rep["pos_weight"] + w_new
                    upd = {
                        "sightings": rep["sightings"] + 1,
                        "lat": (rep["lat"] * rep["pos_weight"] + lat * w_new) / w,
                        "lon": (rep["lon"] * rep["pos_weight"] + lon * w_new) / w,
                        "pos_weight": w,
                    }
                    if accuracy and (rep["accuracy"] is None or accuracy < rep["accuracy"]):
                        upd["accuracy"] = accuracy
                    worse = RANK[sev] > RANK[rep["severity"]]
                    clearer = RANK[sev] == RANK[rep["severity"]] and d.confidence > rep["confidence"] + 0.05
                    if worse or clearer:  # keep the photo that best shows the damage
                        upd.update(severity=sev, confidence=d.confidence, area_frac=area, photo=photo,
                                   photo_raw=photo_raw, blurred=n_blurred)
                    self.store.update_report(rid, **upd)
                self.store.add_sighting(
                    client_id=client_id, report_id=rid, cls=cls, severity=sev, confidence=d.confidence,
                    area_frac=area, lat=lat, lon=lon, accuracy=accuracy, captured_at=captured_at,
                    status=status, distance_m=None if dist is None else round(dist, 2), source=source,
                )
                results.append({
                    "status": status,
                    "distance_m": None if dist is None else round(dist, 2),
                    "dedup_radius_m": round(radius, 1),
                    "report": public_report(self.store.get_report(rid)),
                })
        return results

    def clear(self) -> int:
        """Delete all reports and every stored photo (including photos replaced by a later, clearer view)."""
        n = len(self.store.list_reports(limit=1_000_000))
        self.store.clear()
        for f in self.photos_dir.glob("*.jpg"):
            f.unlink(missing_ok=True)
        return n
