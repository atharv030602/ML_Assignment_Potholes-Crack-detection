# Training report: YOLOv8 segmentation for potholes and cracks

| | |
|---|---|
| Model | **YOLOv8s-seg** (main model, used by the server) and **YOLOv8n-seg** (small model for the phone), both started from COCO weights, 2 classes: `pothole`, `crack` |
| Data | 4 public datasets, 4 631 images, split 70 / 20 / 10 **before** any augmentation; both models use the same split |
| Trained on | Kaggle, 1 × NVIDIA Tesla T4 (16 GB), 100 epochs each: YOLOv8s in 95 min (Ultralytics 8.4.239), YOLOv8n in 65 min (8.4.244) |
| **Test mask mAP@50** | **YOLOv8s: pothole 0.806, crack 0.537, all 0.672** · YOLOv8n: pothole 0.765, crack 0.543, all 0.654 |
| Test mask mAP@50-95 | YOLOv8s: pothole 0.451, crack 0.222, all 0.337 · YOLOv8n: 0.437 / 0.222 / 0.330 |
| Speed | T4 (PyTorch, 640 px): 66.9 FPS (s), 88.5 FPS (n). Laptop CPU (ONNX, 416 px): 9.8 FPS (s), 23 FPS (n). Samsung Galaxy A15 browser (WebGPU, YOLOv8n 416 px): about 2.4 FPS |

Sections 1–7 describe the main YOLOv8s-seg model, section 8 the YOLOv8n-seg phone model.

Files in [`y8s_640/`](y8s_640/): `best.pt`, `results.png`, `results.csv`, `confusion_matrix.png`,
`confusion_matrix_normalized.png`, `val_predictions.jpg`, `metrics.md` / `metrics.json`, `speed.json`, `args.yaml`.
[`y8n_640/`](y8n_640/) has the same files except the confusion matrices (see section 8).

---

## 1. Datasets

| Source | Used for | Images used | Licence |
|---|---|---|---|
| [Potholes Detection Segmentation](https://universe.roboflow.com/project-uyrxf/potholes-detection-segmentation) (Roboflow) | pothole polygons | 650 | CC BY 4.0 |
| [Potholes and Roads Instance Segmentation](https://universe.roboflow.com/road-dataset-rpv8i/potholes-and-roads-instance-segmentation-nga49) (Roboflow) | pothole polygons + road images with no defect (background) | 76 | see dataset page |
| [CRACK500](https://github.com/fyangneil/pavement-crack-detection) | crack masks | 3 368 | research use; Zhang et al. ICIP 2016, Yang et al. T-ITS 2019 |
| [DeepCrack](https://github.com/yhlleo/DeepCrack) | crack masks | 537 | research use; Liu et al. Neurocomputing 2019 |

How they were combined (code in [`data_prep/`](../data_prep/), full numbers in
[`docs/dataset_stats.md`](../docs/dataset_stats.md)):

* **Classes mapped to one scheme.** `Pothole` and `0` became `pothole`. The `road` class of the second Roboflow set was
  dropped. Its 1 279 images that had only boxes (no polygons) were skipped, because a box cannot train a mask.
* **Crack masks turned into polygons.** CRACK500 and DeepCrack give pixel masks. Cracks are 1–5 px wide, and YOLOv8-seg
  learns masks at 1/4 of the input size (160 × 160), where such a line disappears. Each crack was therefore widened by
  2 px on each side (at 640 px scale). Small gaps were closed so one crack is one instance, and holes inside alligator
  cracking were kept as holes.
* **Split first.** The 70/20/10 split (seed 42) was made before training and before any augmentation. It is stratified
  per source and grouped by photo, so the same photo never lands in two splits. The split is saved in
  [`data_prep/split_manifest.csv`](../data_prep/split_manifest.csv).
* **Leak checks.** 9 near-duplicate image pairs (perceptual hash distance ≤ 4) were kept together in one split.
  130 copies that Roboflow had made by augmentation were removed from val/test, so these splits only hold original
  photos.

| Split | Images | Pothole images / instances | Crack images / instances | Background images |
|---|---|---|---|---|
| train | 3 332 (71.9 %) | 566 / 1 389 | 2 733 / 4 765 | 33 |
| val | 860 (18.6 %) | 71 / 207 | 781 / 1 376 | 8 |
| test | 439 (9.5 %) | 43 / 115 | 391 / 702 | 5 |

The shares are not exactly 70/20/10 because whole photo groups move together.

## 2. Training setup

| Setting | Value | Why |
|---|---|---|
| Start weights | `yolov8s-seg.pt` (COCO) | Transfer learning; the brief asks for COCO weights |
| Model size | `s` (11.8 M parameters) | Best accuracy that still trains in under 2 h on a free T4. The smaller `n` model (3.4 M) is trained the same way for the phone (section 8) |
| Image size | 640 | Ultralytics default; potholes seen from a few metres away are still large enough |
| Epochs / patience | 100 / 50 | The brief asks for at least 50 epochs. Patience 50 means early stopping could never end training before epoch 50 |
| Batch | 16 | Fits the T4's 16 GB with AMP |
| Optimizer | `auto`, which picks AdamW (lr0 0.00167, β1 0.9, weight decay 5e-4) | Ultralytics 8.4 picks AdamW for short runs (under 10 000 steps of 64 images; this run had 5 300) and sets the learning rate from the number of classes. `lr0: 0.01` in `args.yaml` is ignored in this mode |
| LR schedule | linear decay to lr0 × 0.01, 3 warm-up epochs | Ultralytics default |
| Mixed precision | on | Faster on the T4 |
| Seed | 0, deterministic | Repeatable runs |
| Image cache | RAM | Faster epochs |

The command and arguments are in [`training/train.py`](../training/train.py) and the Kaggle notebook
[`training/train_kaggle.ipynb`](../training/train_kaggle.ipynb). The arguments Ultralytics actually used are in
[`y8s_640/args.yaml`](y8s_640/args.yaml).

## 3. Augmentations

All of these run during training only, so the val and test images stay untouched.

| Augmentation | Setting | Why it matches the use case |
|---|---|---|
| Horizontal flip | `fliplr=0.5` | A road looks the same mirrored. Vertical flip is off because the phone is never upside down |
| Mosaic | `mosaic=1.0`, off for the last 10 epochs (`close_mosaic=10`) | Four images per sample: more context and more small defects in each batch. Turned off at the end so the model finishes on normal, unstitched frames |
| Scale | `scale=0.5` (0.5–1.5 ×) | While walking, a pothole is seen from about 1 m to 10 m away, so its size in the frame changes a lot |
| Brightness / contrast | `hsv_v=0.4`, plus Albumentations `RandomBrightnessContrast(0.25, 0.25, p=0.4)` | Sun, shade, overcast sky, and the phone's auto-exposure |
| Colour | `hsv_h=0.015`, `hsv_s=0.7` | Different asphalt colours and camera white balance |
| Motion blur | Albumentations `MotionBlur(blur_limit=3–11, p=0.3)` | The phone moves while walking, so live frames are blurred |
| JPEG compression | Albumentations `ImageCompression(55–100, p=0.3)` | Live frames are JPEG-compressed before they reach the model (server mode) |
| Translate | `translate=0.1` | Small shifts in framing |
| Blur, median blur, grayscale, CLAHE | p = 0.01 each | Ultralytics' defaults, kept |

Rotation, shear, mixup and copy-paste are off. A road camera stays level, and pasting potholes onto other images makes
masks that look unrealistic.

## 4. Results

Mask metrics are the ones that count for segmentation. Precision (P) and recall (R) are given at the confidence that
gives the best F1 score.

| Split | Class | Instances | Mask P | Mask R | **Mask mAP@50** | **Mask mAP@50-95** | Box mAP@50 | Box mAP@50-95 |
|---|---|---|---|---|---|---|---|---|
| **test** | pothole | 115 | 0.781 | 0.739 | **0.806** | **0.451** | 0.813 | 0.524 |
| **test** | crack | 702 | 0.698 | 0.520 | **0.537** | **0.222** | 0.580 | 0.378 |
| **test** | all | 817 | 0.740 | 0.630 | **0.672** | **0.337** | 0.697 | 0.451 |
| val | pothole | 207 | 0.791 | 0.658 | 0.739 | 0.389 | 0.726 | 0.423 |
| val | crack | 1 376 | 0.767 | 0.512 | 0.565 | 0.229 | 0.590 | 0.388 |
| val | all | 1 583 | 0.779 | 0.585 | 0.652 | 0.309 | 0.658 | 0.406 |

What the numbers mean:

* **Pothole: 0.806 mask mAP@50 on test**, above the 65 % "strong" mark. Validation is a little lower (0.739). The test set
  has only 43 pothole images (115 potholes), so a few images more or less shift this number by several points. Treat it
  as "about 0.75–0.80", not as an exact value.
* **Crack: 0.537 mask mAP@50 on test**, above the 50 % target but below 65 %. Cracks are long and thin. If the mask is
  off by 2 px in width, the mask IoU of a crack can drop below 0.5 even when the crack is found, and that counts as a
  miss. The box mAP@50 (0.580) is only slightly higher, so the model finds most cracks. The bigger problem is recall
  (0.52): faint hairline cracks are missed. For road reporting, a missed hairline crack matters much less than a
  missed pothole.
* **mAP@50-95 is much lower than mAP@50** for both classes. This is normal for road defects, whose edges are not sharp:
  even two people would not draw the same pothole outline to IoU 0.9.

[`y8s_640/val_predictions.jpg`](y8s_640/val_predictions.jpg) shows predictions on validation images at confidence
0.25.

## 5. Training curves and why training stopped

![results](y8s_640/results.png)

| Epoch | Train seg loss | Val seg loss | Val mask mAP@50 | Val mask mAP@50-95 |
|---|---|---|---|---|
| 1 | 3.02 | 2.97 | 0.216 | 0.081 |
| 10 | 2.40 | 2.23 | 0.537 | 0.232 |
| 30 | 2.16 | 2.07 | 0.638 | 0.296 |
| 46 | 2.04 | **2.02** (lowest) | 0.632 | 0.297 |
| 60 | 1.97 | 2.03 | 0.630 | 0.302 |
| **83** | 1.83 | 2.07 | **0.653** | **0.311** (best) |
| 100 | 1.59 | 2.09 | 0.625 | 0.297 |

**Training stopped because it reached the 100-epoch budget.** That budget was chosen in advance: the brief asks for at
least 50 epochs, and 100 epochs fits in one Kaggle session. Early stopping (patience 50) never triggered, because the
best epoch (83) was less than 50 epochs before the end. `best.pt` is the weights from epoch 83.

The curves show that more epochs would not have helped:

* **Validation mAP stopped rising around epoch 30–40.** Mask mAP@50-95 averaged 0.296 over epochs 50–59 and 0.298 over
  epochs 81–100. The best epoch (83) is only 0.01 above that plateau.
* **Mild overfitting after about epoch 50.** Validation seg loss was lowest at epoch 46 (2.02) and then crept up to 2.09
  by epoch 100, while training seg loss kept falling.
* **The step at epoch 90** is `close_mosaic`. Without mosaic the training images are easier, so training loss drops
  quickly (1.84 → 1.59). Validation does not change, which confirms the model had already learned what it could from
  this data.

The next gain would come from more and better data (section 9), not from more epochs.

## 6. Confusion matrix

![confusion matrix](y8s_640/confusion_matrix_normalized.png)

This is computed on the validation set. Each column is normalised by the true class.

* **Pothole and crack are never confused with each other** (both cross cells are 0). The model separates the two defect
  types cleanly.
* **91 % of potholes and 87 % of cracks are matched** by a prediction with box IoU ≥ 0.5. The rest are missed (bottom
  row): 8 % of potholes and 13 % of cracks. These shares use the very low threshold explained below, so at the app's
  threshold recall is lower. The recall column in section 4 gives the realistic figure.
* **The "background" column looks alarming, but it isn't.** It holds predictions that match no labelled object.
  97 % of them are `crack`, and in absolute numbers there are about 38 000 such crack predictions. The reason:
  Ultralytics 8.4 builds this matrix at the validation confidence threshold (default **0.001**), not at a working threshold.
  Every faint, low-score crack fragment counts. At the app's thresholds (0.35 for potholes, 0.25 for cracks) most of them disappear. The
  precision at the best-F1 threshold (0.77 for cracks on val) is the more useful number. Some of these "false
  positives" are also real cracks that have no label, for example cracks in the pothole photos (see section 9).

## 7. Exported model and speed

`best.pt` was exported to ONNX (opset 17, static shapes) with [`training/export.py`](../training/export.py) at 640, 480,
416 and 320 px. The ONNX files are named after the model and size, for example `y8s_640.onnx`. The server and the phone
page share one post-processing pipeline (letterbox, class-aware NMS, mask = coefficients × prototypes, cropped to the
box). It was written once in Python ([`app/detector.py`](../app/detector.py)) and once in JavaScript
([`app/static/js/yolo.js`](../app/static/js/yolo.js)).

**ONNX vs `best.pt` check.** The check used 8 pothole photos from Wikimedia Commons that the model never saw, at
confidence 0.25. On 7 of the 8, both gave the same detections; confidences differed by at most 0.05, and the union-mask
IoU between the two outputs was 0.93–0.999. On the 8th, `best.pt` found one weak pothole (0.41) that the ONNX model
scored just below 0.25. The cause is padding: Ultralytics pads the image to a rectangle, while the static ONNX model
pads to a 640 × 640 square.

| Where | Runtime | Model | Input | Speed |
|---|---|---|---|---|
| Kaggle Tesla T4 | PyTorch, FP16 | YOLOv8s | 640 | 14.9 ms per image → **66.9 FPS** (58.2 FPS including JPEG decode) |
| Kaggle Tesla T4 | PyTorch, FP16 | YOLOv8n | 640 | 11.3 ms per image → **88.5 FPS** (71.8 FPS including JPEG decode) |
| Laptop, Intel Core i5-8350U (4 cores, 8 threads) | ONNX Runtime CPU | YOLOv8s | 640 | 265 ms → 3.8 FPS |
| Same laptop | ONNX Runtime CPU | YOLOv8s | 416 | 102 ms → 9.8 FPS |
| Same laptop | ONNX Runtime CPU | YOLOv8n | 640 | 98 ms → 10.2 FPS |
| Same laptop | ONNX Runtime CPU | YOLOv8n | 416 | 44 ms → 23 FPS |
| Same laptop | ONNX Runtime CPU | YOLOv8n | 320 | 28 ms → 35 FPS |
| Samsung Galaxy A15 | Chrome, ONNX Runtime Web, WebGPU | YOLOv8n | 416 | 0.9–2.4 FPS for the whole live page loop (camera frame, model, masks, tracker) |

Laptop numbers are the median of 20 runs on a 1280 × 720 frame, including preprocessing and mask post-processing, all
measured in one session. The A15 number is the frame rate the live page itself showed, indoors at night; it rose from
0.9–2 FPS in the first try to about 2.4 FPS once WebGPU and the 416 px model were in use.

**The A15 cannot reach 5 FPS on its own.** The live page measures its frame rate over the first 40 frames and, below
5 FPS, switches to the next smaller export. Even so, this mid-range phone stays below the target. For such phones the
live page can send frames to the server instead (settings → "Run the model on: the server"), where the fast model
runs. Up to 3 frames are in flight at once, so the frame rate follows the server's speed rather than the network
round trip. On the free Render server (0.1 CPU) one streamed frame takes about 1 s, so this mode gives only about
1 FPS there; it needs a server with a full CPU, like the laptop above, where the fast model takes 44 ms per frame.

The server picks its models from the exports it has. With all of them (laptop), it uses `y8s_640` (most accurate) for
`/predict` and `y8n_416` (the cheapest export at ≥ 416 px, 44 ms on the laptop) for frames streamed from phones that
cannot run a model themselves. The free Render deployment (0.1 CPU, 512 MB) only gets the YOLOv8n-seg exports, so
there `/predict` uses `y8n_640`: about 1.1 s of inference and 2 s per request in total, measured over the internet. The phone
runs YOLOv8n-seg in the browser (section 8), because the `s` model is too slow for a mid-range phone GPU.

## 8. Phone model: YOLOv8n-seg

A second model was trained for on-device use in the phone's browser. It uses the same data, split, augmentations and
hyperparameters as the main model; its [`args.yaml`](y8n_640/args.yaml) differs only in the model and run name. It has
3.4 M parameters instead of 11.8 M, and its ONNX file is 14 MB instead of 47 MB.

| Split | Class | Instances | Mask P | Mask R | **Mask mAP@50** | **Mask mAP@50-95** | Box mAP@50 | Box mAP@50-95 |
|---|---|---|---|---|---|---|---|---|
| **test** | pothole | 115 | 0.699 | 0.748 | **0.765** | **0.437** | 0.789 | 0.481 |
| **test** | crack | 702 | 0.718 | 0.482 | **0.543** | **0.222** | 0.576 | 0.371 |
| **test** | all | 817 | 0.708 | 0.615 | **0.654** | **0.330** | 0.682 | 0.426 |
| val | pothole | 207 | 0.712 | 0.662 | 0.716 | 0.388 | 0.696 | 0.406 |
| val | crack | 1 376 | 0.783 | 0.487 | 0.573 | 0.225 | 0.594 | 0.388 |
| val | all | 1 583 | 0.747 | 0.574 | 0.645 | 0.307 | 0.645 | 0.397 |

* **Almost as accurate as the main model.** Pothole mask mAP@50 is 0.04 lower (0.765 vs 0.806), crack is the same
  (0.543 vs 0.537). With only 115 test potholes, a 0.04 difference is within the noise described in section 4.
* **Training curves.** Validation mask mAP@50-95 rose until about epoch 50 and then stayed flat (mean 0.297 over epochs
  50–59, 0.301 over epochs 81–100). The best epoch was **59** (val mask mAP@50 0.643, mAP@50-95 0.307), and `best.pt`
  is from that epoch. Validation seg loss was lowest at epoch 60 (2.01) and ended at 2.05.
* **Why training stopped.** As for the main model, it reached the fixed 100-epoch budget. Early stopping (patience 50)
  would have needed 50 epochs without improvement after epoch 59, which is epoch 109.

| Epoch | Train seg loss | Val seg loss | Val mask mAP@50 | Val mask mAP@50-95 |
|---|---|---|---|---|
| 1 | 3.16 | 2.83 | 0.255 | 0.093 |
| 10 | 2.41 | 2.22 | 0.497 | 0.212 |
| 30 | 2.18 | 2.08 | 0.610 | 0.287 |
| **59** | 2.02 | 2.04 | **0.643** | **0.307** (best) |
| 90 | 1.92 | 2.03 | 0.642 | 0.301 |
| 100 | 1.70 | 2.05 | 0.636 | 0.302 |

![results, YOLOv8n-seg](y8n_640/results.png)

Kaggle installed a newer Ultralytics (8.4.244) for this run. That version saves its plots as `.svg` instead of `.png`,
so the evaluation script, which then only looked for `.png`, did not copy them into the bundle. `results.png` above was
redrawn from the run's `results.csv` with Ultralytics' own `plot_results`. The new `train/sem_loss` and `val/sem_loss`
columns are always 0 for segmentation. The confusion matrices of this run exist only as `.svg` in the Kaggle output
and are not in this folder; the main model's confusion matrix is in section 6.
[`training/evaluate.py`](../training/evaluate.py) now copies both formats.

**ONNX vs `best.pt` check** (same 8 Wikimedia photos as section 7, confidence 0.25): both gave the same detections on
all 8 images (one image has none). Union-mask IoU between the two outputs was 0.96–0.998, except 0.88 on one image,
where the confidences were 0.57 (ONNX) and 0.45. The weak pothole that the YOLOv8s ONNX export missed (section 7) is
found by both YOLOv8n versions (0.46 and 0.48).

## 9. Limitations

* **Not much pothole data.** Only 566 training images (1 389 potholes) have pothole masks, against 2 733 for cracks.
  Most come from a single Roboflow dataset, so the model has seen a limited range of roads, lighting and camera angles.
  Most public pothole datasets have boxes only; 1 279 such images had to be skipped. The small test set (43 images)
  also makes the pothole score uncertain by several points.
* **The crack datasets are close-ups.** CRACK500 and DeepCrack are mostly taken from about 1 m above the pavement,
  looking straight down at a small patch with the crack filling the frame. A phone held while walking looks at the road
  at an angle from a few metres away, where cracks are thinner and further away. The test score for cracks (0.537)
  therefore probably overstates performance on the real road. A quick check confirms this: 5 photos of cracked roads
  from Wikimedia Commons, taken from normal standing height, were sent to the deployed YOLOv8n model at confidence
  0.25. It found cracks (0.40 and 0.28) only in the one close-up photo taken looking straight down; it found nothing in
  3 photos, and in one it called a patch of broken surface a pothole (0.27). Potholes in similar web photos were found
  with 0.69–0.89 confidence. In practice the phone should be tilted down so it looks at the road 1–2 m ahead. The road
  test in the README measures the real-world result.
* **Missing labels across datasets.** The pothole datasets do not label cracks, and the crack datasets do not label
  potholes. When the model correctly finds a crack next to a pothole, it is counted as a false positive and trained
  against. This pulls crack recall down and inflates the background column of the confusion matrix.
* **Crack masks are wider than the real cracks.** Cracks were widened by about 4 px (at 640 px) so the model could learn
  them. The predicted crack masks are therefore "crack regions", not exact crack widths. That is fine for finding and
  reporting cracks, but they cannot be used to measure crack width.
* **Severity depends on distance.** Severity is mask area divided by frame area, compared with thresholds from the
  training set (minor ≤ 0.0085, moderate ≤ 0.044, severe above, for potholes; crack thresholds are almost the same).
  A pothole is rated by its own mask; cracks are rated by all cracks in the frame together, so a web of small cracks
  counts as one damaged patch. The same pothole looks bigger up close. The phone app keeps the worst (closest) view of each
  pothole, which reduces this effect but does not remove it.
* **Few background images.** Only 46 road images with no defect were in the data. The app's confidence thresholds
  (0.35 for potholes, 0.25 for cracks), a track that must be confirmed over 3 frames, and duplicate merging reduce false alarms, but shadows, manhole
  covers and road markings can still trigger them.

## 10. How to reproduce

```bash
pip install -r requirements.txt
python -m data_prep.download --out raw          # reads the Roboflow key from ROBOFLOW_API_KEY
python -m data_prep.build_dataset --raw raw --out datasets/road_damage   # convert, deduplicate, split 70/20/10
python training/train.py --data datasets/road_damage/data.yaml --model yolov8s-seg.pt --name y8s_640
python training/evaluate.py --run runs/seg/y8s_640 --data datasets/road_damage/data.yaml --out training_outputs/y8s_640
python training/export.py --weights training_outputs/y8s_640/best.pt --imgsz 640 416 --out app/static/models
# phone model: the same three steps with --model yolov8n-seg.pt --name y8n_640, exported at 640 480 416 320
```

The Kaggle notebook [`training/train_kaggle.ipynb`](../training/train_kaggle.ipynb) runs all of these steps in order.
