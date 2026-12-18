"""Runtime settings, read once from environment variables (all optional)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
MODELS_DIR = STATIC_DIR / "models"

def _env(name: str, default, cast=str):
    value = os.environ.get(name)
    return default if value in (None, "") else cast(value)


def model_files() -> list[dict]:
    """ONNX exports in static/models, cheapest first. Files are named <variant>_<imgsz>.onnx (y8n_416.onnx).

    ``cost`` is a relative compute estimate: weights size (MB) x (imgsz / 640)^2. YOLOv8s is ~3.4x YOLOv8n, and
    compute grows with the square of the input size. The phone uses it to step down when it is too slow.
    """
    out = []
    for p in sorted(MODELS_DIR.glob("*.onnx")) if MODELS_DIR.exists() else []:
        variant, _, size = p.stem.rpartition("_")
        imgsz = int(size) if size.isdigit() else None
        size_mb = p.stat().st_size / 1e6
        out.append({"path": p, "name": p.stem, "variant": variant or p.stem, "imgsz": imgsz,
                    "size_mb": round(size_mb, 1), "cost": round(size_mb * ((imgsz or 640) / 640) ** 2, 2)})
    return sorted(out, key=lambda m: m["cost"])


def _default_model() -> Path | None:
    """Uploads and /predict use the most expensive (most accurate) export."""
    files = model_files()
    return files[-1]["path"] if files else None


def _default_fast_model() -> Path | None:
    """Live frames streamed from phones that cannot run the model need speed: the cheapest export at >= 416 px."""
    files = model_files()
    fast = [m for m in files if (m["imgsz"] or 0) >= 416] or files
    return fast[0]["path"] if fast else None


@dataclass(frozen=True)
class Settings:
    model_path: Path | None
    fast_model_path: Path | None
    data_dir: Path
    thresholds_path: Path
    # Confidence thresholds. Cracks get a lower one: the model is less sure of thin, faint cracks (crack recall on the
    # test split is ~0.5), while a lower pothole threshold lets feet and wheels in the frame through.
    conf: float  # potholes (and any other class)
    crack_conf: float
    iou: float  # NMS IoU threshold
    max_det: int
    max_side: int  # uploaded photos are downscaled to this before inference and storage
    max_upload_mb: float
    # Two reports of the same class closer than this are the same defect (metres). The GPS accuracy reported by the
    # phone widens the radius, up to dedup_max_radius_m.
    dedup_radius_m: dict[str, float] = field(default_factory=dict)
    dedup_max_radius_m: float = 25.0
    blur: bool = True  # blur faces and number plates before a photo is stored
    admin_token: str | None = None
    # Threads for ONNX Runtime and OpenCV. 0 = their default (all cores). Set 1 on a small CPU share such as
    # Render's free 0.1 CPU, where the container still sees every host core and extra threads only slow things down.
    cpu_threads: int = 0
    # Private Hugging Face dataset repo that keeps reports across restarts (see persist.py); None = local disk only.
    hf_data_repo: str | None = None

    @property
    def class_conf(self) -> dict[str, float]:
        return {"pothole": self.conf, "crack": self.crack_conf}


def load_settings() -> Settings:
    model = os.environ.get("MODEL_PATH")
    data_dir = Path(_env("DATA_DIR", str(APP_DIR / "data")))
    return Settings(
        model_path=Path(model) if model else _default_model(),
        fast_model_path=Path(os.environ["FAST_MODEL_PATH"]) if os.environ.get("FAST_MODEL_PATH") else _default_fast_model(),
        data_dir=data_dir,
        thresholds_path=Path(_env("SEVERITY_THRESHOLDS", str(APP_DIR / "severity_thresholds.json"))),
        conf=_env("CONF_THRESHOLD", 0.35, float),
        crack_conf=_env("CRACK_CONF_THRESHOLD", 0.25, float),
        iou=_env("IOU_THRESHOLD", 0.5, float),
        max_det=_env("MAX_DET", 50, int),
        max_side=_env("MAX_IMAGE_SIDE", 1280, int),
        max_upload_mb=_env("MAX_UPLOAD_MB", 15.0, float),
        dedup_radius_m={
            "pothole": _env("DEDUP_RADIUS_POTHOLE_M", 10.0, float),
            "crack": _env("DEDUP_RADIUS_CRACK_M", 15.0, float),  # cracks are long; one crack spans metres
        },
        dedup_max_radius_m=_env("DEDUP_MAX_RADIUS_M", 25.0, float),
        blur=_env("BLUR_PRIVACY", "1") not in ("0", "false", "no"),
        admin_token=os.environ.get("ADMIN_TOKEN") or None,
        cpu_threads=_env("CPU_THREADS", 0, int),
        hf_data_repo=os.environ.get("HF_DATA_REPO") or None,
    )
