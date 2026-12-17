"""Keep reports across restarts by mirroring the data folder to a private Hugging Face dataset repo.

Free hosting such as Render's free plan has no lasting disk: every restart (a deploy, 15 minutes without traffic,
running out of memory) starts with an empty data folder, so all reports would be lost. With HF_DATA_REPO set
(for example ``atharvmitkari/roadwatch-data``) the server

* downloads the database, the photos and the phone speed-test results from that repo when it starts, and
* uploads a consistent copy of the database plus any new photos a few seconds after each change.

The token comes from HF_TOKEN (or a local ``hf auth login``) and needs read and write access to that repo only.

Only one server should take reports at a time: the database is uploaded as a whole file, so two servers writing at
once would overwrite each other's reports. A server sees the other's reports the next time it starts.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

log = logging.getLogger("uvicorn.error")

DB_NAME, BENCH_NAME, PHOTOS = "reports.sqlite3", "bench.jsonl", "photos"


class DataMirror:
    def __init__(self, repo_id: str, data_dir: Path, delay_s: float = 5.0):
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # keep the server log readable
        from huggingface_hub import HfApi  # imported only when the mirror is switched on

        self.api = HfApi()
        self.repo_id, self.data_dir, self.delay_s = repo_id, Path(data_dir), delay_s
        self.remote_photos: set[str] = set()
        self.last_sync: float | None = None
        self.last_error: str | None = None
        self._snapshot: Callable[[Path], None] | None = None
        self._dirty, self._stop = threading.Event(), threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------------------------------------ startup
    def restore(self) -> int:
        """Replace the local database and photos with the repo's copy. Returns the number of photos restored.

        Raises if the repo cannot be read. The caller must then not start syncing: an empty server would otherwise
        upload its empty database over the saved one.
        """
        from huggingface_hub import snapshot_download

        files = self.api.list_repo_files(self.repo_id, repo_type="dataset")
        self.remote_photos = {f.split("/", 1)[1] for f in files if f.startswith(PHOTOS + "/")}
        if DB_NAME not in files:
            return 0  # nothing saved yet
        with tempfile.TemporaryDirectory() as tmp:
            snapshot_download(self.repo_id, repo_type="dataset", local_dir=tmp,
                              allow_patterns=[DB_NAME, BENCH_NAME, f"{PHOTOS}/*"])
            self.data_dir.mkdir(parents=True, exist_ok=True)
            for suffix in ("", "-wal", "-shm"):  # drop any stale local database before copying the saved one in
                (self.data_dir / (DB_NAME + suffix)).unlink(missing_ok=True)
            shutil.copy2(Path(tmp) / DB_NAME, self.data_dir / DB_NAME)
            if (Path(tmp) / BENCH_NAME).exists():
                shutil.copy2(Path(tmp) / BENCH_NAME, self.data_dir / BENCH_NAME)
            if (Path(tmp) / PHOTOS).exists():
                shutil.copytree(Path(tmp) / PHOTOS, self.data_dir / PHOTOS, dirs_exist_ok=True)
        return len(self.remote_photos)

    def start(self, snapshot: Callable[[Path], None]):
        """Begin uploading changes. ``snapshot(path)`` must write a consistent copy of the database to ``path``."""
        self._snapshot = snapshot
        self._thread = threading.Thread(target=self._run, name="data-mirror", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------------------------------------ changes
    def changed(self):
        """Call after every change to reports, photos or bench results; uploads follow after ``delay_s``."""
        self._dirty.set()

    def stop(self, timeout_s: float = 20.0):
        """Upload pending changes, then stop (called when the server shuts down, e.g. before a redeploy)."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout_s)
        if self._dirty.is_set():
            self._dirty.clear()
            self.sync()

    def status(self) -> dict:
        return {"repo": self.repo_id, "last_sync": self.last_sync, "last_error": self.last_error,
                "photos_saved": len(self.remote_photos), "pending": self._dirty.is_set()}

    def _run(self):
        while not self._stop.is_set():
            if not self._dirty.wait(timeout=1.0):
                continue
            if self._stop.wait(self.delay_s):  # gather a burst of changes into one commit
                return  # stop() uploads what is pending
            self._dirty.clear()
            if not self.sync():
                self._dirty.set()
                self._stop.wait(30)  # back off, then retry

    def sync(self) -> bool:
        """Upload the database, the bench results and new photos; delete photos removed locally. One commit."""
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete

        try:
            with tempfile.TemporaryDirectory() as tmp:
                db_copy = Path(tmp) / DB_NAME
                self._snapshot(db_copy)
                ops = [CommitOperationAdd(DB_NAME, str(db_copy))]
                bench = self.data_dir / BENCH_NAME
                if bench.exists():
                    ops.append(CommitOperationAdd(BENCH_NAME, bench.read_bytes()))
                photos_dir = self.data_dir / PHOTOS
                local = {p.name for p in photos_dir.glob("*.jpg")} if photos_dir.exists() else set()
                new, gone = sorted(local - self.remote_photos), sorted(self.remote_photos - local)
                ops += [CommitOperationAdd(f"{PHOTOS}/{n}", str(photos_dir / n)) for n in new]
                ops += [CommitOperationDelete(f"{PHOTOS}/{n}") for n in gone]
                self.api.create_commit(self.repo_id, repo_type="dataset", operations=ops,
                                       commit_message=f"Reports backup: {len(new)} new photos, {len(gone)} removed")
            self.remote_photos = local
            self.last_sync, self.last_error = time.time(), None
            log.info("data saved to %s (%d new photos, %d removed)", self.repo_id, len(new), len(gone))
            return True
        except Exception as e:  # network or Hub errors: keep serving, retry later
            self.last_error = f"{type(e).__name__}: {e}"[:300]
            log.error("could not save data to %s: %s", self.repo_id, self.last_error)
            return False
