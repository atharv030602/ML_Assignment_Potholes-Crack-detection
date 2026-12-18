"""SQLite storage for reports (one row per physical defect) and sightings (one row per submission).

A *sighting* is every time a phone or upload reports a defect. Sightings of the same defect are merged into one
*report*, which is what the map shows. Keeping both lets the road test show e.g. "41 sightings -> 7 reports".

A report marked wrong by the admin gets ``removed_at``: it leaves the map, the stats and duplicate merging, but stays
in the database so it can be put back and counted as a false alert in the road test.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from .geo import bbox, haversine_m

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    cls          TEXT    NOT NULL,
    severity     TEXT    NOT NULL,
    confidence   REAL    NOT NULL,
    area_frac    REAL    NOT NULL,
    lat          REAL    NOT NULL,
    lon          REAL    NOT NULL,
    accuracy     REAL,
    pos_weight   REAL    NOT NULL DEFAULT 1,
    photo        TEXT    NOT NULL,
    photo_raw    TEXT,
    captured_at  REAL    NOT NULL,
    created_at   REAL    NOT NULL,
    updated_at   REAL    NOT NULL,
    sightings    INTEGER NOT NULL DEFAULT 1,
    source       TEXT,
    device       TEXT,
    blurred      INTEGER NOT NULL DEFAULT 0,
    removed_at   REAL        -- set when the admin removes a wrong detection from the map
);
CREATE INDEX IF NOT EXISTS idx_reports_cls_lat ON reports (cls, lat);
CREATE INDEX IF NOT EXISTS idx_reports_updated ON reports (updated_at);

CREATE TABLE IF NOT EXISTS sightings (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    client_id    TEXT,
    report_id    INTEGER REFERENCES reports (id) ON DELETE CASCADE,
    cls          TEXT    NOT NULL,
    severity     TEXT,
    confidence   REAL,
    area_frac    REAL,
    lat          REAL,
    lon          REAL,
    accuracy     REAL,
    captured_at  REAL,
    received_at  REAL,
    status       TEXT,       -- created | merged
    distance_m   REAL,       -- distance to the report it was merged into
    source       TEXT,
    UNIQUE (client_id, cls)  -- a retried upload (offline queue) cannot create a second sighting
);
"""

REPORT_COLUMNS = (
    "id, cls, severity, confidence, area_frac, lat, lon, accuracy, pos_weight, photo, photo_raw, captured_at, "
    "created_at, updated_at, sightings, source, device, blurred, removed_at"
)


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.RLock()  # also held by the report service across find-then-insert
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self.lock:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.executescript(SCHEMA)
            cols = {r["name"] for r in self.db.execute("PRAGMA table_info(reports)")}
            if "removed_at" not in cols:  # database saved by an older version
                self.db.execute("ALTER TABLE reports ADD COLUMN removed_at REAL")
            self.db.commit()

    def close(self):
        with self.lock:
            self.db.close()

    def snapshot(self, path: Path):
        """Write a consistent copy of the database to ``path`` while the server keeps running (for backups)."""
        dst = sqlite3.connect(str(path))
        try:
            with self.lock:
                self.db.backup(dst)
        finally:
            dst.close()

    # ------------------------------------------------------------------------------------------------ reads
    def get_report(self, report_id: int) -> dict | None:
        with self.lock:
            row = self.db.execute(f"SELECT {REPORT_COLUMNS} FROM reports WHERE id = ?", (report_id,)).fetchone()
        return dict(row) if row else None

    def list_reports(self, since: float | None = None, limit: int = 1000, include_removed: bool = False) -> list[dict]:
        q, where, args = f"SELECT {REPORT_COLUMNS} FROM reports", [], []
        if since is not None:
            where.append("updated_at > ?")
            args.append(since)
        if not include_removed:
            where.append("removed_at IS NULL")
        if where:
            q += " WHERE " + " AND ".join(where)
        q += " ORDER BY updated_at DESC LIMIT ?"
        args.append(limit)
        with self.lock:
            return [dict(r) for r in self.db.execute(q, args).fetchall()]

    def find_nearest(self, cls: str, lat: float, lon: float, radius_m: float) -> tuple[dict, float] | None:
        lat0, lat1, lon0, lon1 = bbox(lat, lon, radius_m)
        with self.lock:
            rows = self.db.execute(
                f"SELECT {REPORT_COLUMNS} FROM reports WHERE cls = ? AND removed_at IS NULL "
                "AND lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?",
                (cls, lat0, lat1, lon0, lon1),
            ).fetchall()
        best = None
        for r in rows:
            d = haversine_m(lat, lon, r["lat"], r["lon"])
            if d <= radius_m and (best is None or d < best[1]):
                best = (dict(r), d)
        return best

    def find_sighting(self, client_id: str, cls: str) -> dict | None:
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM sightings WHERE client_id = ? AND cls = ?", (client_id, cls)
            ).fetchone()
        return dict(row) if row else None

    def stats(self) -> dict:
        with self.lock:
            by = self.db.execute("SELECT cls, severity, COUNT(*) n FROM reports WHERE removed_at IS NULL "
                                 "GROUP BY cls, severity").fetchall()
            removed = self.db.execute("SELECT COUNT(*) FROM reports WHERE removed_at IS NOT NULL").fetchone()[0]
            sight = self.db.execute("SELECT status, COUNT(*) n FROM sightings GROUP BY status").fetchall()
        out = {"reports": 0, "by_type": {}, "by_severity": {}, "removed": removed,
               "sightings": {r["status"]: r["n"] for r in sight}}
        for r in by:
            out["reports"] += r["n"]
            out["by_type"][r["cls"]] = out["by_type"].get(r["cls"], 0) + r["n"]
            out["by_severity"][r["severity"]] = out["by_severity"].get(r["severity"], 0) + r["n"]
        out["sightings"]["total"] = sum(r["n"] for r in sight)
        return out

    # ------------------------------------------------------------------------------------------------ writes
    def insert_report(self, **f) -> int:
        now = time.time()
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO reports (cls, severity, confidence, area_frac, lat, lon, accuracy, pos_weight, photo, "
                "photo_raw, captured_at, created_at, updated_at, sightings, source, device, blurred) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)",
                (f["cls"], f["severity"], f["confidence"], f["area_frac"], f["lat"], f["lon"], f.get("accuracy"),
                 f["pos_weight"], f["photo"], f.get("photo_raw"), f["captured_at"], now, now, f.get("source"),
                 f.get("device"), f.get("blurred", 0)),
            )
            self.db.commit()
            return int(cur.lastrowid)

    def update_report(self, report_id: int, **fields):
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self.lock:
            self.db.execute(f"UPDATE reports SET {cols} WHERE id = ?", (*fields.values(), report_id))
            self.db.commit()

    def set_removed(self, report_id: int, removed: bool) -> bool:
        """Take a report off the map (wrong detection) or put it back. Returns False if there is no such report."""
        now = time.time()
        with self.lock:
            cur = self.db.execute("UPDATE reports SET removed_at = ?, updated_at = ? WHERE id = ?",
                                  (now if removed else None, now, report_id))
            self.db.commit()
            return cur.rowcount > 0

    def add_sighting(self, **f):
        with self.lock:
            self.db.execute(
                "INSERT OR IGNORE INTO sightings (client_id, report_id, cls, severity, confidence, area_frac, lat, "
                "lon, accuracy, captured_at, received_at, status, distance_m, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (f.get("client_id"), f["report_id"], f["cls"], f["severity"], f["confidence"], f["area_frac"],
                 f["lat"], f["lon"], f.get("accuracy"), f["captured_at"], time.time(), f["status"],
                 f.get("distance_m"), f.get("source")),
            )
            self.db.commit()

    def clear(self):
        """Delete all reports and sightings (photo files are removed by the report service)."""
        with self.lock:
            self.db.execute("DELETE FROM sightings")
            self.db.execute("DELETE FROM reports")
            self.db.commit()
