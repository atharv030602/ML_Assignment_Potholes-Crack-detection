"""Download the raw datasets into ``<out>/<source>/``.

    python -m data_prep.download --out raw --roboflow-key $ROBOFLOW_API_KEY

* Roboflow datasets: exported in ``yolov8`` (polygon) format through the Roboflow API (free account key).
* CRACK500: the authors publish one 1.98 GB zip containing five datasets. Only CRACK500's three crop archives
  (~206 MB) are needed, so we read them straight out of the remote zip with HTTP range requests.
  If the host refuses range requests we fall back to downloading the whole zip with gdown.
* DeepCrack: a 68 MB zip in the authors' GitHub repository.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

from .sources import SOURCES

CRACK500_DRIVE_ID = "13_vDYl54Mrd34dddX9w4ppAEiuWv4MlD"
CRACK500_URL = f"https://drive.usercontent.google.com/download?id={CRACK500_DRIVE_ID}&export=download&confirm=t"
CRACK500_MEMBERS = ["traincrop.zip", "valcrop.zip", "testcrop.zip"]
DEEPCRACK_URL = "https://github.com/yhlleo/DeepCrack/raw/master/dataset/DeepCrack.zip"


class HttpRangeFile:
    """Minimal seekable read-only file over HTTP range requests (enough for ``zipfile``)."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.status != 206:
                raise IOError("server ignored the Range header")
            data = r.read()
        self.pos += len(data)
        return data


def _write_source_json(folder: Path, key: str, extra: dict | None = None):
    meta = {k: v for k, v in SOURCES[key].items() if k != "rf"} | (extra or {})
    (folder / "SOURCE.json").write_text(json.dumps(meta, indent=2))


def download_deepcrack(out: Path):
    dst = out / "deepcrack"
    if (dst / "train_img").exists():
        print("[deepcrack] already present")
        return
    dst.mkdir(parents=True, exist_ok=True)
    zpath = dst / "DeepCrack.zip"
    print("[deepcrack] downloading", DEEPCRACK_URL)
    urllib.request.urlretrieve(DEEPCRACK_URL, zpath)
    zipfile.ZipFile(zpath).extractall(dst)
    zpath.unlink()
    _write_source_json(dst, "deepcrack")


def download_crack500(out: Path):
    dst = out / "crack500"
    if all((dst / m.replace(".zip", "")).exists() for m in CRACK500_MEMBERS):
        print("[crack500] already present")
        return
    dst.mkdir(parents=True, exist_ok=True)
    try:
        outer = zipfile.ZipFile(HttpRangeFile(CRACK500_URL))
        for member in CRACK500_MEMBERS:
            print(f"[crack500] range-extracting {member}")
            local = dst / member
            with outer.open(f"pavement crack datasets/CRACK500/{member}") as src, open(local, "wb") as f:
                shutil.copyfileobj(src, f, 8 << 20)
            zipfile.ZipFile(local).extractall(dst)
            local.unlink()
    except Exception as e:  # noqa: BLE001 - any failure -> full download fallback
        print(f"[crack500] range download failed ({e}); downloading the full 2 GB zip with gdown")
        import gdown

        full = dst / "pavement_crack_datasets.zip"
        gdown.download(id=CRACK500_DRIVE_ID, output=str(full), quiet=False)
        with zipfile.ZipFile(full) as outer:
            for member in CRACK500_MEMBERS:
                local = dst / member
                with outer.open(f"pavement crack datasets/CRACK500/{member}") as src, open(local, "wb") as f:
                    shutil.copyfileobj(src, f, 8 << 20)
                zipfile.ZipFile(local).extractall(dst)
                local.unlink()
        full.unlink()
    _write_source_json(dst, "crack500")


def download_roboflow(out: Path, key: str, api_key: str, version: int | None):
    from roboflow import Roboflow

    dst = out / key
    if (dst / "data.yaml").exists():
        print(f"[{key}] already present")
        return
    workspace, project_id = SOURCES[key]["rf"]
    project = Roboflow(api_key=api_key).workspace(workspace).project(project_id)
    if version is None:
        version = max(int(str(v.version).split("/")[-1]) for v in project.versions())
    print(f"[{key}] downloading {workspace}/{project_id} version {version} (yolov8 format)")
    project.version(version).download("yolov8", location=str(dst), overwrite=True)
    info = {"roboflow_version": version}
    for attr in ("license", "licence"):
        if getattr(project, attr, None):
            info["licence_from_api"] = getattr(project, attr)
    _write_source_json(dst, key, info)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("raw"))
    ap.add_argument("--roboflow-key", default=os.environ.get("ROBOFLOW_API_KEY"))
    ap.add_argument("--rf-seg-version", type=int, default=None, help="pin a Roboflow version (default: latest)")
    ap.add_argument("--rf-roads-version", type=int, default=None)
    ap.add_argument("--only", nargs="*", default=None, help="subset of: rf_potholes_seg rf_potholes_roads crack500 deepcrack")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    want = set(args.only or SOURCES)

    if "deepcrack" in want:
        download_deepcrack(args.out)
    if "crack500" in want:
        download_crack500(args.out)
    for key, ver in (("rf_potholes_seg", args.rf_seg_version), ("rf_potholes_roads", args.rf_roads_version)):
        if key in want:
            if not args.roboflow_key:
                raise SystemExit(f"{key}: set ROBOFLOW_API_KEY or pass --roboflow-key (free at roboflow.com)")
            download_roboflow(args.out, key, args.roboflow_key, ver)
    print("done ->", args.out.resolve())


if __name__ == "__main__":
    main()
