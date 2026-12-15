# Data preparation

```bash
python -m data_prep.download --out raw              # needs ROBOFLOW_API_KEY for the two Roboflow sets
python -m data_prep.build_dataset --raw raw --out datasets/road_damage
```

Outputs: `datasets/road_damage/` (YOLO-seg, `data.yaml`), `data_prep/split_manifest.csv` (which file went to which
split and why), `docs/dataset_stats.md`, `docs/label_preview.jpg`, `app/severity_thresholds.json`.

## Which datasets and why

| Source | Class | Why chosen |
|---|---|---|
| Potholes Detection Segmentation (Roboflow) | pothole | Polygon masks ready for YOLOv8; photos taken from road level, close to a walking phone's view. CC BY 4.0. |
| Potholes and Roads Instance Segmentation (Roboflow) | pothole | More potholes from other roads/cameras. Its `road` class is dropped; images with only `road` become **background** images, which teach the model that plain asphalt, lane paint and shadows aren't damage (fewer false alerts). |
| CRACK500 | crack | 3,368 crops (640×360) of 500 asphalt photos **taken with a phone**: the closest domain to our test walk. |
| DeepCrack | crack | 537 images from 188 photos of asphalt and concrete cracks at several scales; adds variety in width and texture. |

Not used:
* **pothole-segmentation (Hugging Face, keremberke)**: built from Roboflow pothole images. It would add near-copies of
  images we already have, and copies on both sides of the split inflate test mAP.
* **CrackSeg9k**: it already contains CRACK500 and DeepCrack, so adding it would duplicate them. Its other sources are
  largely walls and masonry, not roads. It's the fallback if crack mAP is too low (pavement sub-sources only, never
  together with CRACK500 or DeepCrack).

## How they are combined

1. **One class space.** `0 = pothole`, `1 = crack`. Roboflow polygons are kept. Instances of other classes are
   dropped. Images whose pothole label is only a box (no mask) are skipped, because keeping them would teach "this
   pothole is background".
   * Class names come from each source's own `data.yaml`. Where they aren't self-explanatory, `sources.py` holds an
     explicit `class_map`. The *Potholes and Roads* export names its classes `['0', 'road']`, so `'0'` maps to
     pothole and `road` is dropped.
   * The build **stops** if a source loses every instance to the class mapping. It **warns** if a source ends up
     more than 50% background. The label preview marks such sources in red. Without these checks, a mis-mapped
     source would quietly become thousands of "background" images showing real potholes.
2. **Crack masks → polygons** (`mask_to_polygons.py`):
   * *Closing* (7 px at 640 scale) joins fragments of one crack, so it becomes one instance.
   * *Dilation* (radius 2 px at 640 scale) widens cracks. YOLOv8-seg computes its mask loss at ¼ resolution
     (160×160), where a 1–2 px crack breaks apart. Measured: without dilation, DeepCrack cracks split into
     **2.12×** as many pieces at mask-head resolution; with radius ≥ 1 px they stay intact (**0.94×**). Radius 2 leaves
     margin for scale augmentation, which can shrink images to 0.5×.
   * Holes inside crack networks (asphalt enclosed by alligator cracking) are kept by splicing them into the polygon,
     so they aren't labelled as crack.
   * QA: rasterising the polygons exactly as Ultralytics does reproduces the processed masks with mean IoU
     **0.987** (DeepCrack) and **0.991** (CRACK500 val).
3. **No leakage across splits.**
   * Photo groups: Roboflow augmentation copies of one photo (`name_jpg.rf.<hash>`), CRACK500 crops of one photo
     (`20160222_081011_*`) and DeepCrack crops of one photo (`11296-*`) always go to the same split. DeepCrack's 537
     images come from only 188 photos, so a random split would leak.
   * Perceptual-hash near-duplicates (pHash, Hamming distance ≤ 4/64) across all sources are merged into the same
     split unit.
4. **Split first: 70 / 20 / 10** by split unit, stratified per source, seed 42, before any augmentation. In
   val/test, one image is kept per Roboflow photo group, because the other copies are pre-augmented duplicates.
5. **Selection.** Background images are capped at 10%. Optional per-source caps (`--cap crack500=1500`) are
   available if one class dominates.

## Known limitations (and why they matter)

* **Viewpoint gap.** The crack datasets are mostly top-down close-ups. While walking, the phone sees the road at an
  angle from 1–5 m. Expect lower crack recall on the walk than on the test split.
* **Missing labels across datasets.** Pothole photos may contain unlabelled cracks, and crack photos rarely contain
  potholes. The model is sometimes penalised for correctly finding a crack in a pothole image, which pulls crack
  precision down.
* **Dilated crack masks.** Masks are a few pixels wider than the hand labels, so crack mAP@50-95 (strict IoU) is
  computed against these widened masks.
