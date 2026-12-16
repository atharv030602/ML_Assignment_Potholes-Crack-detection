"""Runtime settings, read once from environment variables (all optional)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
MODELS_DIR = STATIC_DIR / "models"

# Server model preference: the 640 px export is the most accurate; smaller ones are for slow phones.
_MODEL_CANDIDATES = ("best_640.onnx", "best_480.onnx", "best_416.onnx", "best.onnx")


def _env(name: str, default, cast=str):
    value = os.environ.get(name)
    return default if value in (None, "") else cast(value)


def _default_model() -> Path | None:
    for name in _MODEL_CANDIDATES:
        if (MODELS_DIR / name).exists():
            return MODELS_DIR / name
    found = sorted(MODELS_DIR.glob("*.onnx")) if MODELS_DIR.exists() else []
    return found[0] if found else None


@dataclass(frozen=True)
class Settings:
    model_path: Path | None
    data_dir: Path
    thresholds_path: Path
    conf: float  # detection confidence threshold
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


def load_settings() -> Settings:
    model = os.environ.get("MODEL_PATH")
    data_dir = Path(_env("DATA_DIR", str(APP_DIR / "data")))
    return Settings(
        model_path=Path(model) if model else _default_model(),
        data_dir=data_dir,
        thresholds_path=Path(_env("SEVERITY_THRESHOLDS", str(APP_DIR / "severity_thresholds.json"))),
        conf=_env("CONF_THRESHOLD", 0.35, float),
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
    )
