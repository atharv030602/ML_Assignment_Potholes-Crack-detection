"""Evaluate a trained model on the held-out TEST split and collect the training files for submission.

    python training/evaluate.py --run runs/seg/y8s_640 --data datasets/road_damage/data.yaml --out training_outputs/y8s_640

Produces in ``--out``:
  results.png, confusion_matrix.png (+ normalised)   copied from the training run (validation set); .svg on
                                                      Ultralytics 8.4.244+, which no longer writes .png plots
  val_predictions.jpg                                 3x3 grid of test images with predicted masks
  best.pt                                             trained weights
  metrics.json / metrics.md                           per-class mask + box mAP@50 and mAP@50-95 on test (and val)
  speed.json                                          latency / FPS on this machine
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np


def per_class(metrics, names) -> dict:
    out = {}
    for i, c in enumerate(metrics.seg.ap_class_index):
        c = int(c)
        out[names[c]] = {
            "instances": int(metrics.nt_per_class[c]) if hasattr(metrics, "nt_per_class") else None,
            "mask_P": float(metrics.seg.p[i]),
            "mask_R": float(metrics.seg.r[i]),
            "mask_mAP50": float(metrics.seg.ap50[i]),
            "mask_mAP50_95": float(metrics.seg.ap[i]),
            "box_mAP50": float(metrics.box.ap50[i]),
            "box_mAP50_95": float(metrics.box.ap[i]),
        }
    out["all"] = {
        "mask_P": float(metrics.seg.mp),
        "mask_R": float(metrics.seg.mr),
        "mask_mAP50": float(metrics.seg.map50),
        "mask_mAP50_95": float(metrics.seg.map),
        "box_mAP50": float(metrics.box.map50),
        "box_mAP50_95": float(metrics.box.map),
    }
    return out


def pick_test_images(data_yaml: Path, n: int, seed: int) -> list[Path]:
    """Pick test images showing each class (balanced), deterministic."""
    import yaml

    d = yaml.safe_load(data_yaml.read_text())
    root = Path(d["path"])
    imgs = sorted((root / d["test"]).glob("*"))
    by_cls = {0: [], 1: []}
    for p in imgs:
        lab = root / "labels" / "test" / (p.stem + ".txt")
        classes = {int(line.split()[0]) for line in lab.read_text().splitlines() if line.strip()} if lab.exists() else set()
        for c in classes:
            by_cls[c].append(p)
    rng = random.Random(seed)
    picked = []
    for c in (0, 1):
        picked += rng.sample(by_cls[c], min(len(by_cls[c]), (n + 1) // 2))
    return picked[:n]


def grid(images: list[np.ndarray], cols: int, tile=(480, 360)) -> np.ndarray:
    tiles = [cv2.resize(im, tile) for im in images]
    while len(tiles) % cols:
        tiles.append(np.zeros((tile[1], tile[0], 3), np.uint8))
    return np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])


def epochs_info(run: Path) -> dict:
    rows = list(csv.DictReader(open(run / "results.csv")))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    key = "metrics/mAP50-95(M)"
    best = max(rows, key=lambda r: float(r[key]))
    return {
        "epochs_run": len(rows),
        "best_epoch_by_val_mask_mAP50_95": int(float(best["epoch"])),
        "best_val_mask_mAP50": float(best["metrics/mAP50(M)"]),
        "best_val_mask_mAP50_95": float(best[key]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="training run dir (contains weights/best.pt)")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("training_outputs"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-preview", type=int, default=9)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import torch
    from ultralytics import YOLO

    weights = args.run / "weights" / "best.pt"
    model = YOLO(str(weights))
    names = model.names

    # ---- metrics on test (the number we report) and val (for the generalisation gap)
    report = {}
    for split in ("test", "val"):
        m = model.val(data=str(args.data), split=split, imgsz=args.imgsz, batch=args.batch, plots=True,
                      project=str(args.run), name=f"eval_{split}", exist_ok=True)
        report[split] = per_class(m, names)
    report["training"] = epochs_info(args.run)

    # ---- copy training files. Ultralytics <= 8.4.239 saves plots as .png, 8.4.244 as .svg: copy whichever exists.
    for stem in ("results", "confusion_matrix", "confusion_matrix_normalized"):
        for ext in (".png", ".svg"):
            if (args.run / f"{stem}{ext}").exists():
                shutil.copy2(args.run / f"{stem}{ext}", args.out / f"{stem}{ext}")
    for f in ("results.csv", "args.yaml"):
        if (args.run / f).exists():
            shutil.copy2(args.run / f, args.out / f)
    shutil.copy2(weights, args.out / "best.pt")

    # ---- prediction grid on test images
    picks = pick_test_images(args.data, args.n_preview, args.seed)
    results = model.predict([str(p) for p in picks], imgsz=args.imgsz, conf=0.25, verbose=False)
    cv2.imwrite(str(args.out / "val_predictions.jpg"), grid([r.plot(line_width=2) for r in results], cols=3),
                [cv2.IMWRITE_JPEG_QUALITY, 88])

    # ---- speed: end-to-end (pre + inference + post) on test images
    import yaml

    d = yaml.safe_load(args.data.read_text())
    test_imgs = sorted((Path(d["path"]) / d["test"]).glob("*"))[:110]
    for p in test_imgs[:10]:
        model.predict(str(p), imgsz=args.imgsz, verbose=False)  # warm-up
    t0, per_img = time.perf_counter(), []
    for p in test_imgs[10:]:
        r = model.predict(str(p), imgsz=args.imgsz, verbose=False)[0]
        per_img.append(sum(r.speed.values()))
    wall = (time.perf_counter() - t0) / max(len(test_imgs) - 10, 1)
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    speed = {
        "device": device,
        "imgsz": args.imgsz,
        "pipeline_ms_mean": round(float(np.mean(per_img)), 2),
        "fps_pipeline": round(1000 / float(np.mean(per_img)), 1),
        "fps_wall_incl_image_decode": round(1 / wall, 1),
    }
    (args.out / "speed.json").write_text(json.dumps(speed, indent=2))
    report["speed"] = speed
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))

    # ---- markdown table
    md = ["| split | class | instances | mask P | mask R | **mask mAP@50** | **mask mAP@50-95** | box mAP@50 | box mAP@50-95 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for split in ("test", "val"):
        for cls, v in report[split].items():
            md.append(f"| {split} | {cls} | {v.get('instances') or ''} | {v['mask_P']:.3f} | {v['mask_R']:.3f} | "
                      f"**{v['mask_mAP50']:.3f}** | **{v['mask_mAP50_95']:.3f}** | {v['box_mAP50']:.3f} | {v['box_mAP50_95']:.3f} |")
    md += ["", f"Training: {report['training']}", "", f"Speed: {speed}"]
    (args.out / "metrics.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
