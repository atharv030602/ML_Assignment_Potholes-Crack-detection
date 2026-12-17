# Real-time Pothole & Crack Detection

Walk along a road with a phone camera. A YOLOv8 segmentation model finds **potholes** and **cracks**, draws their
masks live, and reports each defect once — photo, GPS location and severity — to a live map dashboard.

> Work in progress. See [PLAN.md](PLAN.md) for the build plan.

| | |
|---|---|
| Live link | _TBD_ |
| Demo video | _TBD_ |
| Model | YOLOv8s-seg (server) and YOLOv8n-seg (on the phone), 2 classes (`pothole`, `crack`), trained from COCO weights |
| Test mask mAP@50 | YOLOv8s: pothole **0.806**, crack **0.537**, all 0.672 (mAP@50-95: 0.451 / 0.222 / 0.337) |
| Phone model (YOLOv8n) | test mask mAP@50: pothole 0.765, crack 0.543, all 0.654; 23 FPS at 416 px on a laptop CPU |
| Training report | [training_outputs/training_report.md](training_outputs/training_report.md) |

## Repository layout

```
data_prep/          download, convert, deduplicate and split the datasets
training/           training / evaluation / export scripts + Kaggle notebook
training_outputs/   results.png, confusion_matrix.png, val_predictions.jpg, best.pt, training_report.md
app/                FastAPI server, dashboard, upload page, live phone page
road_test/          real road test log and counts
docs/               figures used in this README
```

## Datasets

| Dataset | Used for | Licence |
|---|---|---|
| Potholes Detection Segmentation (Roboflow, `project-uyrxf`) | pothole | CC BY 4.0 |
| Potholes and Roads Instance Segmentation (Roboflow, `road-dataset-rpv8i`) | pothole + background | _see dataset page_ |
| CRACK500 (Zhang et al., ICIP 2016 / Yang et al., T-ITS 2019) | crack | research use, cite paper |
| DeepCrack (Liu et al., Neurocomputing 2019) | crack | research use, cite paper |

Details of how they were combined: see `data_prep/README.md` (generated stats in `docs/dataset_stats.md`).
