"""Deploy the server to a Hugging Face Space (Docker SDK, CPU basic: 2 vCPU, 16 GB). Spaces are served over HTTPS,
which phones require for the camera and GPS. Since 2026 Hugging Face only allows Docker Spaces on PRO accounts
(creating one on a free account fails with 402); the free alternative is Render, see render.yaml.

    hf auth login                                  # once; paste a token with "write" access
    python deploy/deploy_hf.py --space roadwatch   # creates or updates https://<user>-roadwatch.hf.space

Uploads the Dockerfile and app/ (ONNX models and severity thresholds included) in one commit, and sets the
ADMIN_TOKEN secret used to clear test reports (DELETE /api/reports). The token is kept in the git-ignored .env file.
"""

from __future__ import annotations

import argparse
import secrets
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/atharv030602/ML_Assignment_Potholes-Crack-detection"

SPACE_README = f"""---
title: RoadWatch pothole and crack detection
emoji: 🛣️
colorFrom: green
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

Real-time pothole and crack segmentation (YOLOv8-seg) with GPS reports on a live map.

* `/` map dashboard · `/live` phone camera · `/upload` photo upload · `/bench` phone speed test · `/docs` API
* Code, training files and report: {GITHUB}
"""


def admin_token() -> str:
    env = ROOT / ".env"
    lines = env.read_text(encoding="utf-8").splitlines() if env.exists() else []
    for line in lines:
        if line.startswith("ADMIN_TOKEN="):
            return line.split("=", 1)[1].strip()
    token = secrets.token_urlsafe(24)
    env.write_text("\n".join([*lines, f"ADMIN_TOKEN={token}"]) + "\n", encoding="utf-8")
    return token


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="roadwatch", help="Space name under your account")
    args = ap.parse_args()

    models = sorted((ROOT / "app/static/models").glob("*.onnx"))
    if not models:
        raise SystemExit("no ONNX models in app/static/models; export them first (training/export.py)")
    if not (ROOT / "app/severity_thresholds.json").exists():
        print("WARNING: app/severity_thresholds.json missing; the server will use default severity thresholds")

    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.space}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_secret(repo_id, "ADMIN_TOKEN", admin_token())

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        shutil.copy2(ROOT / "Dockerfile", stage / "Dockerfile")
        shutil.copytree(ROOT / "app", stage / "app", ignore=shutil.ignore_patterns("data", "__pycache__", "*.pyc"))
        (stage / "README.md").write_text(SPACE_README, encoding="utf-8")
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=stage,
                          delete_patterns=["app/**", "Dockerfile", "README.md"],  # drop files removed locally
                          commit_message="Deploy from GitHub repo")

    host = f"{user}-{args.space}".lower().replace("_", "-").replace(".", "-")
    print(f"Space:     https://huggingface.co/spaces/{repo_id}")
    print(f"Live link: https://{host}.hf.space   (the Docker build takes a few minutes)")
    print("Models:   ", ", ".join(m.name for m in models))


if __name__ == "__main__":
    main()
