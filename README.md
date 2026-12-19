# Real-time Pothole & Crack Detection

Walk along a road with a phone camera. A YOLOv8 segmentation model finds **potholes** and **cracks** and draws their
masks live. Each defect is reported once, with photo, GPS location and severity, to a map dashboard that updates live.

| | |
|---|---|
| Live link | **https://roadwatch-b3a6.onrender.com** (map) · [`/live`](https://roadwatch-b3a6.onrender.com/live) phone camera · [`/upload`](https://roadwatch-b3a6.onrender.com/upload) photo upload · [`/docs`](https://roadwatch-b3a6.onrender.com/docs) API. Free Render plan: after 15 min without visitors, the first request takes about a minute |
| Demo video | [Watch on Google Drive](https://drive.google.com/file/d/1_OGPBXy3GRB7rJBnD3TrPiuC2cVz0HiG/view?usp=sharing) |
| Model | YOLOv8s-seg (server) and YOLOv8n-seg (phone and free server), 2 classes (`pothole`, `crack`), trained from COCO weights. ONNX files: [huggingface.co/atharvmitkari/roadwatch-models](https://huggingface.co/atharvmitkari/roadwatch-models) |
| Test mask mAP@50 | YOLOv8s: pothole **0.806**, crack **0.537**, all 0.672 (mAP@50-95: 0.451 / 0.222 / 0.337) |
| Phone model (YOLOv8n) | Test mask mAP@50: pothole 0.765, crack 0.543, all 0.654. 23 FPS at 416 px on a laptop CPU, about 2.4 FPS in the browser of a Samsung Galaxy A15 |
| Training report | [training_outputs/training_report.md](training_outputs/training_report.md): data, split, augmentations, curves, why training stopped, per-class scores, confusion matrix, speed, limitations |
| Road test | [Road test](#road-test) below |

## Contents

1. [What you can do](#what-you-can-do)
2. [How it works](#how-it-works)
3. [No duplicate reports](#no-duplicate-reports)
4. [Severity](#severity)
5. [API](#api)
6. [Run it yourself](#run-it-yourself)
7. [Deployment](#deployment)
8. [Road test](#road-test)
9. [Training](#training)
10. [Bonus features](#bonus-features)
11. [Limitations](#limitations)
12. [Repository layout](#repository-layout)

## What you can do

| Page | What it does |
|---|---|
| **`/`** map dashboard | OpenStreetMap with one pin per defect: **P** for pothole, **C** for crack, coloured by severity. New reports appear without a reload (server-sent events) and are listed in a feed. Filters by type and severity, counts per severity. Clicking a pin shows the photo with the mask drawn on it, type, severity, confidence, time, latitude, longitude, GPS accuracy and how often the defect was seen. Works on phones too |
| **`/live`** phone camera | The phone camera with masks drawn live, a frame-rate counter and the GPS accuracy. Confirmed defects are reported to the map automatically; a log shows what was sent and what was skipped as a duplicate |
| **`/upload`** | Upload a road photo. The masks, confidence and severity are drawn on it. Tick "report" to put it on the map, with the phone's location, typed coordinates, or the GPS stored in the photo |
| **`/docs`** | Interactive API documentation (`/predict` and the report endpoints) |
| **`/bench`** | Speed test that runs every exported model on the phone with each available backend |
| **`/admin`** | For the operator, with the server's admin token: every report with its photo, newest first. A wrong detection (a foot, a scooter, a shadow) can be taken off the map and put back. Removed reports stay listed and count as false alerts. With the token saved, map popups also get a remove button |

Some pins on the live map are demo data: web photos of potholes placed at random spots in Nagpur, marked `upload`.
They are listed, with credits, in [docs/demo_photo_credits.md](docs/demo_photo_credits.md).

The camera and GPS only work over HTTPS. The live link is HTTPS; for a server on your own computer, see
[Run it yourself](#run-it-yourself).

## How it works

```
 phone (/live)                                    server (FastAPI)                          dashboard (/)
 ┌──────────────────────────────────────┐        ┌───────────────────────────────────┐     ┌──────────────┐
 │ camera frame                         │ photo, │ POST /api/reports                 │     │ map pins,    │
 │ → YOLOv8n-seg in the browser         │ GPS,   │ → severity, privacy blur          │ SSE │ popups,      │
 │   (ONNX Runtime Web: WebGPU or WASM) │ masks  │ → merge with a report nearby      │ ──► │ feed         │
 │ → masks drawn on screen              │ ─────► │ → SQLite + photo on disk          │     │              │
 │ → tracker: one report per defect     │        │                                   │     │              │
 │ (offline: queued in IndexedDB)       │        │ POST /predict (upload page, API)  │     │              │
 └──────────────────────────────────────┘        └───────────────────────────────────┘     └──────────────┘
```

* **One model, two runtimes.** `best.pt` is exported to ONNX at 640, 480, 416 and 320 px. The server runs it with
  ONNX Runtime ([`app/detector.py`](app/detector.py)) and the phone with ONNX Runtime Web
  ([`app/static/js/yolo.js`](app/static/js/yolo.js)). Both share the same post-processing: letterbox, class-aware NMS,
  mask = coefficients × prototypes, cropped to the box.
* **Model on the phone.** The live page downloads a YOLOv8n-seg export (14 MB) and runs it on the phone's GPU (WebGPU)
  or CPU (WASM). It measures its frame rate over the first 40 frames. Below 5 FPS it switches to the next smaller
  input size and remembers the choice for that phone.
* **Model on the server.** Phones that are too slow can send frames to the server instead (⚙ → "Run the model on:
  the server"). Frames are scaled to 480 px and up to 3 are in flight at once, so the frame rate follows the server's
  speed rather than the network round trip. The server uses its cheapest export of at least 416 px for these frames
  and its most accurate model for `/predict`.
* **The report photo has no overlay.** The phone sends the clean camera frame plus its masks. The server draws the
  masks itself and keeps both versions, so the dashboard shows the mask and the raw photo stays available.
* **Live updates.** Every new or changed report is pushed to open dashboards over server-sent events
  (`/api/stream`). In a test from a phone, the report reached the server about 0.2 s after the photo was taken, and
  the open dashboard showed it straight away. Each popup shows this delay.

## No duplicate reports

A pothole stays in view for many frames, and the same pothole may be passed again later or by another phone. It is
reported once, and later sightings are merged into that report. There are two layers.

**1. On the phone ([`app/static/js/live.js`](app/static/js/live.js))**

* A tracker links detections across frames by box overlap (IoU ≥ 0.15). A track survives up to 6 missed frames
  (motion blur, a passing foot).
* A track is reported only after it has been seen in **3 frames**, so a one-frame flicker never makes a report.
* Each track is reported once. If the same track later shows a worse severity (usually because the phone got closer),
  that view is sent again, and the server merges it into the same report.
* A new track of the same type within 8 m (or the GPS accuracy, at most 20 m) of a report sent in the last 60 s is
  the same defect seen again, so it is not sent.

**2. On the server ([`app/reports.py`](app/reports.py))**

* A new sighting is merged into an existing report of the **same type** within
  `radius = min(max(base, GPS accuracy), 25 m)`, where `base` is **10 m for potholes** and **15 m for cracks**
  (cracks are long). Using the GPS accuracy means that a phone with a ±15 m fix still matches the pothole it sees
  again. The 25 m cap stops a poor indoor fix from swallowing every defect on the street.
* A merge adds to the sighting count and moves the pin to the average of all fixes, weighted by GPS accuracy. The
  photo and severity are replaced only if the new view is worse, or the same severity with clearly higher confidence.
* There is no time window: a pothole does not move, so seeing it again tomorrow is still the same pothole.
* Every phone report carries a `client_id`. A retry after a network error, or from the offline queue, is recognised
  and not counted twice.
* The search for a nearby report and the insert happen under one lock, so two phones reporting the same pothole at
  the same moment still create one report.
* Reports removed as wrong detections on `/admin` are ignored when merging, so a real pothole at the same spot still
  gets its own report.

`/api/config` returns the radii in use.

## Severity

Severity is the area of the defect's mask divided by the area of the frame, compared with two thresholds per class.
The thresholds are the thirds (33rd and 67th percentile) of mask areas in the **training split**, so a third of the
training potholes are minor, a third moderate and a third severe. They are in
[`app/severity_thresholds.json`](app/severity_thresholds.json).

| Class | minor | moderate | severe |
|---|---|---|---|
| pothole | up to 0.85 % of the frame | up to 4.36 % | above 4.36 % |
| crack | up to 0.82 % | up to 4.23 % | above 4.23 % |

Which area counts:

* **Pothole:** each pothole on its own. A report takes the largest pothole in the frame, because one deep hole is what
  damages a wheel.
* **Crack:** all cracks in the frame together (the union of their masks, so two overlapping pieces of the same crack
  are not counted twice). A web of many small cracks is one badly damaged patch of road, even if no single crack is
  large. Each crack in the frame shows this shared rating, and `/predict` returns it in `by_type`.

The same pothole looks bigger up close, so severity depends on distance. The phone sends a worse view again, and the
server keeps the worst view of each defect, which reduces this effect.

## API

Full interactive documentation: **`/docs`**.

**Confidence thresholds:** a detection is kept only if the model is at least this sure. Potholes use **0.35**, cracks
**0.25**. Cracks are thin and faint, so the model is less sure of them (crack recall on the test split is about 0.5),
and 0.35 hid real cracks. A lower pothole threshold would let feet and wheels at the bottom of the frame through as
potholes, so it stays at 0.35. The upload page and the live page have a slider for each.

**Detect in a photo**

```bash
curl -F file=@road.jpg https://roadwatch-b3a6.onrender.com/predict
# also put it on the map:
curl -F file=@road.jpg -F lat=21.1458 -F lon=79.0882 -F accuracy=8 -F report=true https://roadwatch-b3a6.onrender.com/predict
```

A real response from the live server (polygon shortened):

```json
{
  "image": {"width": 204, "height": 148},
  "model": "y8n_640.onnx",
  "timing_ms": {"preprocess_ms": 5.4, "inference_ms": 1017.3, "postprocess_ms": 188.9},
  "conf_thresholds": {"pothole": 0.35, "crack": 0.25},
  "count": 1,
  "detections": [
    {"class_id": 0, "class": "pothole", "confidence": 0.8909, "severity": "severe", "area_frac": 0.3335,
     "box": [16.2, 23.6, 199.6, 103.5], "polygons": [[[0.07843, 0.47973], [0.07843, 0.54054], "..."]]}
  ],
  "by_type": {"pothole": {"count": 1, "area_frac": 0.3335, "severity": "severe"}},
  "location": null
}
```

Fields of `/predict` (form data):

| Field | Meaning |
|---|---|
| `file` | the photo (JPEG, PNG or WebP) |
| `lat`, `lon`, `accuracy` | optional location; without them, the GPS in the photo's EXIF data is used if present |
| `report` | `true` to also put the detections on the map; the response then has a `reports` list |
| `annotate` | `true` to get the photo with masks drawn, as base64 JPEG |
| `conf` | confidence threshold for every class (default: 0.35 for potholes, 0.25 for cracks) |
| `crack_conf` | confidence threshold for cracks only; overrides `conf` for cracks |

`box` is in pixels of the uploaded image; polygon points are fractions (0–1) of its width and height.
`by_type` gives, per class, the number of detections, the area that decides severity and the severity.
`reports[].status` is `created`, `merged` (same defect as an existing report) or `duplicate` (a retry of a report
already received).

**Other endpoints**

| Endpoint | Purpose |
|---|---|
| `POST /api/reports` | report from the live page: clean photo + JSON with GPS, `client_id` and the phone's masks |
| `GET /api/reports` | all reports (`?since=` for changes only) |
| `GET /api/reports/{id}` | one report |
| `GET /api/reports.geojson` | all reports as GeoJSON, e.g. for QGIS or geojson.io |
| `GET /api/stream` | server-sent events: `report` for every new or changed report |
| `GET /api/stats` | counts per type and severity |
| `DELETE /api/reports/{id}` | take a wrong report off the map (kept, can be restored); admin token |
| `POST /api/reports/{id}/restore` | put a removed report back on the map; admin token |
| `GET /api/admin/reports` | all reports including removed ones; admin token |
| `DELETE /api/reports` | delete all reports and photos; needs the header `x-admin-token` set to `ADMIN_TOKEN` |
| `GET /health` | model loaded, uptime, backup status |

## Run it yourself

Python 3.11 or newer.

```bash
git clone https://github.com/atharv030602/ML_Assignment_Potholes-Crack-detection.git
cd ML_Assignment_Potholes-Crack-detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r app/requirements.txt                    # server only; requirements.txt adds training and data tools

# the ONNX models are not in git; download them from the model repo
hf download atharvmitkari/roadwatch-models --include "*.onnx" --local-dir app/static/models

uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000. With all exports present, the server uses `y8s_640` for `/predict` and `y8n_416` for
frames streamed from phones. To use the phone camera, the phone needs an **HTTPS** address. An HTTPS tunnel to port
8000 gives one, for example `cloudflared tunnel --url http://localhost:8000`.

Or with Docker (the build downloads the YOLOv8n exports):

```bash
docker build -t roadwatch . && docker run -p 7860:7860 roadwatch
```

**Settings (environment variables)**

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | most accurate export found | model for `/predict` |
| `FAST_MODEL_PATH` | cheapest export of at least 416 px | model for frames streamed from phones |
| `CONF_THRESHOLD`, `CRACK_CONF_THRESHOLD`, `IOU_THRESHOLD` | 0.35, 0.25, 0.5 | detection thresholds (potholes, cracks) and NMS overlap |
| `DEDUP_RADIUS_POTHOLE_M`, `DEDUP_RADIUS_CRACK_M`, `DEDUP_MAX_RADIUS_M` | 10, 15, 25 | duplicate merging radii |
| `BLUR_PRIVACY` | 1 | blur faces and number plates in stored photos |
| `ADMIN_TOKEN` | not set | allows `DELETE /api/reports` |
| `DATA_DIR` | `app/data` | SQLite database and photos |
| `CPU_THREADS` | 0 (all cores) | threads for ONNX Runtime and OpenCV; 1 on a small CPU share |
| `HF_DATA_REPO`, `HF_TOKEN` | not set | back up reports to a private Hugging Face dataset (see [Deployment](#deployment)) |

## Deployment

The live link runs on **Render's free plan** from [`render.yaml`](render.yaml) and the [`Dockerfile`](Dockerfile).
Render rebuilds the image on every push that changes `app/` or the Dockerfile. The build downloads the YOLOv8n-seg
ONNX exports from the Hugging Face model repo.

The free plan has limits:

* **0.1 CPU and 512 MB.** Only the YOLOv8n-seg exports are deployed. `/predict` takes about 2 s (about 1.1 s of it is
  the model), and a frame streamed from a phone takes about 1 s.
* **Privacy blur is off there.** The face and plate detectors took 30–50 s per photo on 0.1 CPU. On a normal CPU they
  take under 0.5 s, and they are on by default.
* **Sleep.** After 15 min without visitors the service sleeps; the next request wakes it in about a minute.
* **No lasting disk.** Every restart starts with an empty disk. With `HF_DATA_REPO` set, the server keeps its reports
  anyway ([`app/persist.py`](app/persist.py)). At start it loads the database, photos and speed-test results from a
  private Hugging Face dataset repo. A few seconds after each change it uploads a consistent copy of the database and
  any new photos. `HF_TOKEN`, a token with write access to that one repo, is set in the Render dashboard and is not in
  the repository. Only one server should take reports at a time, because the database is uploaded as one file.

## Road test

### Test 1: 18 Dec 2026, morning, Nagpur, phone on a scooter

The live page ran on a Samsung Galaxy A15 with YOLOv8n on the phone, at confidence 0.35 for both classes (before the
crack threshold was lowered to 0.25). The first run took 37 minutes (08:16–08:53). The reports of that run lie
3.0 km apart if joined by straight lines, so the road covered was longer. A short second run followed at 10:35.
GPS accuracy of the reports was 2–6 m, with one at 30 m. Each report photo was checked by hand.

| Result | Count | Reports |
|---|---|---|
| Reports sent | 12 | #7–#18 |
| Real defects found | 3 | #8, #12, #15 |
| False alerts | 9 | #7, #9, #10, #11, #13, #14, #16, #17, #18 |
| Missed | not counted | no tally of the potholes passed was kept; the photo of #7 shows a pothole the model did not mask |

Only 3 of the 12 alerts (25 %) were real. The false alerts had two causes:

* **The scooter and feet at the bottom of the frame (5):** #9, #10, #11 and #13 are the front of the scooter, and #16
  is feet, reported as a crack. Training photos never show these. Close to the camera they are large, dark, rounded
  shapes, like a pothole.
* **Bare ground at the road edge (4):** #7 is plain road just ahead, #14 and #17 are soil at the road edge, and #18 is
  a strip of paver blocks. Only 46 of the training images are roads with no defect, so the model has seen little
  plain ground.

False alerts are taken off the map on the admin page. They stay there, so they can still be counted.

For the next test, the phone is held so that the bottom of the frame shows road about 1 m ahead, without feet or the
vehicle in it.

### Test 2: recorded walk

_To be added: a walk of at least 500 m on the footpath, filmed for the demo video. Defects found, missed and false
alerts are counted from the phone's screen recording._

## Training

| | YOLOv8s-seg (server) | YOLOv8n-seg (phone) |
|---|---|---|
| Parameters / ONNX size | 11.8 M / 47 MB | 3.4 M / 14 MB |
| Test mask mAP@50: pothole / crack / all | **0.806** / **0.537** / 0.672 | 0.765 / 0.543 / 0.654 |
| Test mask mAP@50-95: pothole / crack / all | 0.451 / 0.222 / 0.337 | 0.437 / 0.222 / 0.330 |
| Best epoch (of 100) | 83 | 59 |
| Training time (Kaggle T4) | 95 min | 65 min |

* **Data:** 4 631 images from 4 public datasets, split **70 / 20 / 10 before training and augmentation**, grouped by
  photo so no photo is in two splits ([`data_prep/split_manifest.csv`](data_prep/split_manifest.csv)).
* **Augmentations:** horizontal flip, mosaic, scale, brightness and contrast, motion blur, and JPEG compression.
* **Why training stopped:** both models ran the full 100-epoch budget. The validation score had flattened well before
  that, and early stopping (patience 50) would not have ended training earlier.

Curves, confusion matrix, per-class precision and recall, and speed on GPU, CPU and phone are in the
**[training report](training_outputs/training_report.md)**.

To reproduce:

```bash
pip install -r requirements.txt
python -m data_prep.download --out raw                 # needs ROBOFLOW_API_KEY
python -m data_prep.build_dataset --raw raw --out datasets/road_damage
python training/train.py --data datasets/road_damage/data.yaml --model yolov8s-seg.pt --name y8s_640
python training/evaluate.py --run runs/seg/y8s_640 --data datasets/road_damage/data.yaml --out training_outputs/y8s_640
python training/export.py --weights training_outputs/y8s_640/best.pt --imgsz 640 416 --out app/static/models
```

The Kaggle notebook [`training/train_kaggle.ipynb`](training/train_kaggle.ipynb) runs the same steps on a free GPU.

### Datasets

| Dataset | Used for | Licence |
|---|---|---|
| [Potholes Detection Segmentation](https://universe.roboflow.com/project-uyrxf/potholes-detection-segmentation) (Roboflow) | pothole | CC BY 4.0 |
| [Potholes and Roads Instance Segmentation](https://universe.roboflow.com/road-dataset-rpv8i/potholes-and-roads-instance-segmentation-nga49) (Roboflow) | pothole + road images without defects | see dataset page |
| [CRACK500](https://github.com/fyangneil/pavement-crack-detection) (Zhang et al., ICIP 2016; Yang et al., T-ITS 2019) | crack | research use, cite paper |
| [DeepCrack](https://github.com/yhlleo/DeepCrack) (Liu et al., Neurocomputing 2019) | crack | research use, cite paper |

How they were combined: [`data_prep/README.md`](data_prep/README.md) and [`docs/dataset_stats.md`](docs/dataset_stats.md).

## Bonus features

| Feature | Status |
|---|---|
| Offline mode | ✅ Reports made without a network wait in the phone's IndexedDB and are sent when it is back. The `client_id` stops a retry from counting twice |
| Face and number-plate blur | ✅ OpenCV Haar cascades blur faces and plates before a photo is stored (`BLUR_PRIVACY`). On by default; off on the free Render server because of its 0.1 CPU |
| Model on the phone | ✅ YOLOv8n-seg in the browser with ONNX Runtime Web (WebGPU, or WASM with threads), stepping down to a smaller input size on slow phones |
| Mobile dashboard | ✅ The map dashboard adapts to phone screens |
| Road health map | ❌ Not built. Pins are coloured by severity, but there is no score per road |

## Limitations

* **Slow phones.** A mid-range phone (Samsung Galaxy A15) runs the phone model at about 2.4 FPS, below the 5 FPS
  target. Server mode helps only with a server that has a full CPU; the free Render server manages about 1 FPS.
* **Cracks seen from a distance.** The crack training data are close-ups taken looking straight down. On ordinary
  road photos the model mostly misses cracks, so the phone should be tilted down to look 1–2 m ahead.
* **Little pothole data.** 566 training images have pothole masks, most of them from one dataset.
* **Severity depends on distance**, as explained in [Severity](#severity).

Section 9 of the [training report](training_outputs/training_report.md) has the details and numbers.

## Repository layout

```
app/                FastAPI server (main.py), model (detector.py), duplicate merging (reports.py), storage
                    (store.py), HF backup (persist.py); web pages in app/static (map, live camera, upload, speed test)
data_prep/          download, convert, deduplicate and split the datasets; split_manifest.csv
training/           training, evaluation and export scripts, Kaggle notebook
training_outputs/   training_report.md; per model: best.pt, results.png, metrics, args.yaml (+ confusion matrix for y8s)
docs/               dataset statistics and label preview
deploy/             older Hugging Face Space deploy script (Docker Spaces now need a paid plan)
Dockerfile, render.yaml   the server image and the Render service behind the live link
requirements.txt    everything (training, data, server); app/requirements.txt is the server only
```

The models are trained with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0). The map uses
[Leaflet](https://leafletjs.com) and © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors.
