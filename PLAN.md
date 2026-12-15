# Build plan — Real-time Pothole & Crack Detection

Deadline: **19 Dec 2026, 10:00 IST**.

## Architecture

```
 Phone browser (/live)                              Server: FastAPI on Hugging Face Spaces (HTTPS)
 ┌──────────────────────────────────┐               ┌────────────────────────────────────────┐
 │ camera → YOLOv8-seg (ONNX Runtime │  POST report  │ SQLite + photos                        │
 │ Web) → mask overlay, FPS counter  │ ────────────▶ │ geo-dedup (merge within ~10 m)         │
 │ tracker → confirm → severity      │               │ SSE push ──▶ Leaflet map dashboard     │
 │ GPS + offline queue (IndexedDB)   │  WebSocket    │ POST /predict (best.pt), /upload page  │
 └──────────────────────────────────┘  (fallback)   └────────────────────────────────────────┘
```

* **On-device inference first.** A free 2-vCPU Space cannot guarantee 5 FPS for YOLOv8s-seg plus network latency.
  On-device inference decouples FPS from mobile data, earns the "model on phone" bonus, and only small report
  payloads travel. Server streaming (`/ws/infer`) is kept as a fallback.
* **HF Spaces (Docker)**: free, 16 GB RAM, HTTPS (browsers require HTTPS for camera + GPS).

## Datasets

| Class | Dataset | Why |
|---|---|---|
| pothole | Roboflow *Potholes Detection Segmentation* | YOLOv8 polygons, CC BY 4.0, road-level viewpoint |
| pothole + background | Roboflow *Potholes and Roads* | `road` class dropped; road-only images become background (fewer false alerts) |
| crack | CRACK500 | asphalt photographed with a phone — closest domain to our walk |
| crack | DeepCrack | more crack variety |

Not used: HF keremberke (derived from Roboflow pothole data → near-duplicate leakage), CrackSeg9k (already contains
CRACK500 + DeepCrack, plus wall/masonry images).

Pipeline: unify to YOLO-seg `{0: pothole, 1: crack}` → crack masks to polygons (dilated, because the YOLOv8 mask head
works at 1/4 resolution) → perceptual-hash dedup + photo-level grouping → **70/20/10 group split before anything
else** → train-only augmentation.

## Model

YOLOv8s-seg from COCO weights, 640 px, 100 epochs, patience 50 (≥ 50 epochs guaranteed), Kaggle P100.
YOLOv8n-seg in parallel as the on-phone candidate. Augmentations: flip-LR, mosaic, brightness/contrast, scale,
motion blur, JPEG compression. Report per-class mask mAP@50 and mAP@50-95 on the held-out test split.

## Live system

* Tracker confirms a detection after ≥ 3 hits in 5 frames → **one report per track**.
* Server merges same-class reports within max(10 m, GPS accuracy) (15 m for cracks) → **one pin per defect**.
* Severity = mask area / frame area, per-class thresholds from training-set tertiles.
* Dashboard: Leaflet + OSM, Server-Sent Events, popup with photo / type / severity / time / lat / lon.

## Schedule

| Day | Work |
|---|---|
| Tue 15 | repo, data prep scripts, start training on Kaggle |
| Wed 16 | test-set eval + training files; FastAPI, dashboard, upload page; deploy |
| Thu 17 | `/live` page: on-device ONNX, tracker, GPS, severity, dedup, fallback; local test |
| Fri 18 | 500 m road walk, counts, demo video, bonuses (blur, road health map, offline) |
| Sat 19 | README polish, final checks, submit before 10:00 |
