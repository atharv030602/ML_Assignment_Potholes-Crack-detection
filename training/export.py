"""Export trained weights to ONNX for the phone (ONNX Runtime Web) and the CPU server.

    python training/export.py --weights training_outputs/best.pt --imgsz 640 480 416 --out app/static/models

Static input shapes are used: ONNX Runtime Web (WebGPU / WASM) is fastest with fixed shapes, and the phone page picks
the largest size that still reaches >= 5 FPS on the device.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640])
    ap.add_argument("--out", type=Path, default=Path("app/static/models"))
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    for size in args.imgsz:
        model = YOLO(str(args.weights))
        path = Path(model.export(format="onnx", imgsz=size, opset=args.opset, simplify=True, dynamic=False))
        dst = args.out / f"{args.weights.stem}_{size}.onnx"
        shutil.move(path, dst)
        print(f"exported {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
