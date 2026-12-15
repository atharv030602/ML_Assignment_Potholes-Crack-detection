"""Train the 2-class YOLOv8 segmentation model (pothole, crack) from COCO-pretrained weights.

    python training/train.py --data datasets/road_damage/data.yaml --model yolov8s-seg.pt --name y8s_640

Augmentations and why
---------------------
Ultralytics built-ins (geometric / colour, applied on the fly to the train split only):
* ``fliplr=0.5``   roads look the same mirrored left-right.  ``flipud=0`` — the camera is never upside down.
* ``mosaic=1.0``   4-image mosaics: more context variety and more small objects per batch. Switched off for the last
                   10 epochs (``close_mosaic``) so the model finishes on realistic, un-stitched images.
* ``scale=0.5``    random zoom 0.5-1.5x: potholes are seen from 1-10 m away while walking.
* ``hsv_v=0.4``    brightness change (sun / shade / overcast); ``hsv_s`` / ``hsv_h`` defaults for colour casts.
* ``translate=0.1`` small shifts.
Albumentations (passed through ``augmentations=``, replaces Ultralytics' default list):
* ``MotionBlur``   the phone moves while walking -> blurred frames at 5+ FPS.
* ``RandomBrightnessContrast``  low-contrast asphalt, harsh noon light, phone auto-exposure.
* ``ImageCompression``  live frames are JPEG-compressed before inference / upload.
* ``Blur`` / ``MedianBlur`` / ``CLAHE`` / ``ToGray`` at 1% — Ultralytics' defaults, kept.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_augmentations(motion_blur_p: float):
    import albumentations as A

    return [
        A.MotionBlur(blur_limit=(3, 11), p=motion_blur_p),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.4),
        A.ImageCompression(quality_range=(55, 100), p=0.3),
        A.Blur(p=0.01),
        A.MedianBlur(p=0.01),
        A.ToGray(p=0.01),
        A.CLAHE(p=0.01),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8s-seg.pt", help="COCO-pretrained starting weights")
    ap.add_argument("--name", default="y8s_640")
    ap.add_argument("--project", default="runs/seg")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=50, help=">= 50 guarantees at least 50 epochs")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--cache", default="ram", help="ram | disk | none")
    ap.add_argument("--fraction", type=float, default=1.0, help="use a fraction of train (smoke tests)")
    ap.add_argument("--motion-blur-p", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        cache=False if args.cache == "none" else args.cache,
        fraction=args.fraction,
        project=args.project,
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        deterministic=True,
        pretrained=True,
        optimizer="auto",
        cos_lr=False,
        # geometric / colour augmentation
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        close_mosaic=10,
        scale=0.5,
        translate=0.1,
        degrees=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        augmentations=build_augmentations(args.motion_blur_p),
        # segmentation
        overlap_mask=True,
        mask_ratio=4,
        plots=True,
        save_period=10,  # periodic checkpoints in case a free GPU session dies
    )
    save_dir = Path(results.save_dir if results is not None else model.trainer.save_dir)
    summary = {
        "weights": str(save_dir / "weights" / "best.pt"),
        "start_weights": args.model,
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "imgsz": args.imgsz,
        "batch": args.batch,
    }
    (save_dir / "train_args_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
