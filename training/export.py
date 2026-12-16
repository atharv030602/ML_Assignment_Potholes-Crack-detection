"""Export trained weights to ONNX for the phone (ONNX Runtime Web) and the CPU server.

    python training/export.py --weights training_outputs/y8s_640/best.pt --imgsz 640 480 416 320 --out app/static/models

Files are named ``<variant>_<size>.onnx`` (e.g. ``y8s_640.onnx``, ``y8n_416.onnx``), with the variant read from the
checkpoint's training arguments, so exports of the YOLOv8s and YOLOv8n runs can sit side by side.

Static input shapes are used: ONNX Runtime Web (WebGPU / WASM) is fastest with fixed shapes, and the phone page picks
the largest model that still reaches >= 5 FPS on the device.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


def variant_prefix(model) -> str | None:
    """'yolov8s-seg.pt' in the checkpoint's train_args -> 'y8s'."""
    train_model = str(((model.ckpt or {}).get("train_args") or {}).get("model", ""))
    m = re.search(r"yolov8([nsmlx])-seg", train_model)
    return f"y8{m.group(1)}" if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640])
    ap.add_argument("--out", type=Path, default=Path("app/static/models"))
    ap.add_argument("--prefix", default=None, help="file name prefix (default: model variant, e.g. y8s)")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    for size in args.imgsz:
        model = YOLO(str(args.weights))
        prefix = args.prefix or variant_prefix(model) or args.weights.stem
        path = Path(model.export(format="onnx", imgsz=size, opset=args.opset, simplify=True, dynamic=False))
        dst = args.out / f"{prefix}_{size}.onnx"
        shutil.move(path, dst)
        print(f"exported {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
