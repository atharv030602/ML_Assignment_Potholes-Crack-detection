"""Loaders that turn each raw dataset into a common list of ``Sample`` records.

Every loader returns samples with
* ``group``: images that must land in the same split (augmented copies of one photo, crops of one photo),
* ``polygons``: list of (class_id, (N, 2) array of *normalised* xy) in our unified class space.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from .mask_to_polygons import MaskConversionConfig, mask_to_polygons

CLASSES = {0: "pothole", 1: "crack"}
POTHOLE, CRACK = 0, 1
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Metadata used for the README / stats. Licences are as published by each dataset owner.
SOURCES = {
    "rf_potholes_seg": {
        "name": "Potholes Detection Segmentation (Roboflow)",
        "url": "https://universe.roboflow.com/project-uyrxf/potholes-detection-segmentation",
        "licence": "CC BY 4.0",
        "rf": ("project-uyrxf", "potholes-detection-segmentation"),
        # No explicit map: any class whose name contains "pothole" -> pothole, everything else dropped.
    },
    "rf_potholes_roads": {
        "name": "Potholes and Roads Instance Segmentation (Roboflow)",
        "url": "https://universe.roboflow.com/road-dataset-rpv8i/potholes-and-roads-instance-segmentation-nga49",
        "licence": "see dataset page (recorded in raw/rf_potholes_roads/SOURCE.json)",
        "rf": ("road-dataset-rpv8i", "potholes-and-roads-instance-segmentation-nga49"),
        # The Roboflow export names its classes ['0', 'road']; '0' is the pothole class (dataset has pothole + road).
        # Explicit map: class name (lower-case) -> our class id, or None to drop.
        "class_map": {"0": POTHOLE, "pothole": POTHOLE, "potholes": POTHOLE, "road": None},
    },
    "crack500": {
        "name": "CRACK500",
        "url": "https://github.com/fyangneil/pavement-crack-detection",
        "licence": "research use; cite Zhang et al. ICIP 2016 and Yang et al. T-ITS 2019",
    },
    "deepcrack": {
        "name": "DeepCrack",
        "url": "https://github.com/yhlleo/DeepCrack",
        "licence": "research use; cite Liu et al. Neurocomputing 2019",
    },
}


@dataclass
class Sample:
    source: str
    image: Path
    group: str
    width: int
    height: int
    polygons: list[tuple[int, np.ndarray]] = field(default_factory=list)
    roboflow_augmented: bool = False  # group may contain Roboflow augmentation copies

    @property
    def is_background(self) -> bool:
        return not self.polygons

    def count(self, cls: int) -> int:
        return sum(1 for c, _ in self.polygons if c == cls)


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)


# --------------------------------------------------------------------------------------------- Roboflow (YOLOv8)
_RF_STEM = re.compile(r"^(?P<orig>.+?)(?:_(?:jpg|jpeg|png|bmp))?\.rf\.[0-9a-f]+$", re.IGNORECASE)


def _rf_group(stem: str) -> str:
    m = _RF_STEM.match(stem)
    return m.group("orig") if m else stem


def build_class_map(names: list, source: str) -> tuple[dict[int, int], list[str]]:
    """Map a source's class indices to our ids. Uses ``SOURCES[source]['class_map']`` when given (names not listed
    there are dropped with a warning), otherwise the name heuristic "contains 'pothole'"."""
    explicit = SOURCES[source].get("class_map")
    class_map, dropped = {}, []
    for i, n in enumerate(names):
        key = str(n).strip().lower()
        if explicit is not None:
            target = explicit.get(key)
            if key not in explicit:
                print(f"[{source}] WARNING: class {n!r} is not in the explicit class_map -> dropped")
        else:
            target = POTHOLE if "pothole" in key else None
        if target is None:
            dropped.append(str(n))
        else:
            class_map[i] = target
    return class_map, dropped


def load_roboflow_yolo(root: Path, source: str, stats: dict) -> list[Sample]:
    """Load a Roboflow ``yolov8`` export (train/valid/test folders are ignored: we re-split everything)."""
    data_yaml = next(root.rglob("data.yaml"))
    names = yaml.safe_load(data_yaml.read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    class_map, dropped = build_class_map(names, source)
    stats.update({
        "class_names_in_source": [str(n) for n in names],
        "class_mapping": {str(names[i]): CLASSES[c] for i, c in class_map.items()},
        "dropped_classes": dropped,
    })

    samples, n_box_only_images, n_dropped_instances = [], 0, 0
    for img in _images(root):
        if img.parent.name != "images":
            continue
        label = img.parent.parent / "labels" / (img.stem + ".txt")
        lines = label.read_text().split("\n") if label.exists() else []
        with Image.open(img) as im:  # header only, much faster than decoding
            w, h = im.size
        polys, box_only = [], False
        for line in lines:
            parts = line.split()
            if not parts:
                continue
            cls = int(parts[0])
            coords = np.array(parts[1:], dtype=np.float32)
            if cls not in class_map:
                n_dropped_instances += 1
                continue
            if len(coords) < 6:  # a box label inside a segmentation dataset: mask unknown
                box_only = True
                continue
            polys.append((class_map[cls], coords.reshape(-1, 2).clip(0, 1)))
        if box_only:  # keeping it would teach "this pothole is background"
            n_box_only_images += 1
            continue
        samples.append(
            Sample(source, img, f"{source}:{_rf_group(img.stem)}", w, h, polys, roboflow_augmented=True)
        )
    kept = sum(len(s.polygons) for s in samples)
    stats.update({
        "kept_instances": kept,
        "skipped_box_only_images": n_box_only_images,
        "dropped_instances_other_classes": n_dropped_instances,
    })
    if kept == 0 and n_dropped_instances > 0:  # a silent all-background source would poison training
        raise SystemExit(
            f"[{source}] all {n_dropped_instances} instances were dropped. Class names in data.yaml: {names}. "
            f"Add/fix the 'class_map' entry for '{source}' in data_prep/sources.py."
        )
    return samples


# --------------------------------------------------------------------------------------------- mask datasets
def _mask_samples(pairs, source: str, group_fn, cfg: MaskConversionConfig, stats: dict) -> list[Sample]:
    samples, no_crack = [], 0
    for img, mask_path in pairs:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        h, w = mask.shape
        polys = mask_to_polygons(mask, cfg)
        if not polys:
            no_crack += 1
        norm = [(CRACK, (p / np.array([w, h], np.float32)).clip(0, 1)) for p in polys]
        samples.append(Sample(source, img, f"{source}:{group_fn(img.stem)}", w, h, norm))
    stats["images_without_crack_after_conversion"] = no_crack
    return samples


def load_crack500(root: Path, cfg: MaskConversionConfig, stats: dict) -> list[Sample]:
    """CRACK500 crops: ``<date>_<time>_<x>_<y>.jpg`` + same-stem ``.png`` mask. Group = original photo."""
    pairs = []
    for img in _images(root):
        if img.suffix.lower() != ".jpg" or "crop" not in img.parent.name:
            continue  # use the 640x360 crops only; full-size 'data' folders would duplicate them
        mask = img.with_suffix(".png")
        if mask.exists():
            pairs.append((img, mask))
    group = lambda stem: "_".join(stem.split("_")[:2])  # 20160222_081011_1_361 -> 20160222_081011
    return _mask_samples(pairs, "crack500", group, cfg, stats)


def load_deepcrack(root: Path, cfg: MaskConversionConfig, stats: dict) -> list[Sample]:
    """DeepCrack: ``*_img/<name>.jpg`` + ``*_lab/<name>.png``. Names like ``11296-14`` are crops of photo 11296."""
    pairs = []
    for img in _images(root):
        if not img.parent.name.endswith("_img"):
            continue
        mask = img.parent.parent / img.parent.name.replace("_img", "_lab") / (img.stem + ".png")
        if mask.exists():
            pairs.append((img, mask))
    return _mask_samples(pairs, "deepcrack", lambda stem: stem.split("-")[0], cfg, stats)


def load_all(raw: Path, cfg: MaskConversionConfig) -> tuple[list[Sample], dict]:
    loaders = {
        "rf_potholes_seg": lambda st: load_roboflow_yolo(raw / "rf_potholes_seg", "rf_potholes_seg", st),
        "rf_potholes_roads": lambda st: load_roboflow_yolo(raw / "rf_potholes_roads", "rf_potholes_roads", st),
        "crack500": lambda st: load_crack500(raw / "crack500", cfg, st),
        "deepcrack": lambda st: load_deepcrack(raw / "deepcrack", cfg, st),
    }
    samples, stats = [], {}
    for name, fn in loaders.items():
        if not (raw / name).exists():
            print(f"[sources] {name}: not found under {raw} -> skipped")
            continue
        st: dict = {}
        got = fn(st)
        st["images"] = len(got)
        st["background_images"] = sum(s.is_background for s in got)
        stats[name] = st
        print(f"[sources] {name}: {len(got)} images {st}")
        if got and st["background_images"] / len(got) > 0.5:
            print(f"[sources] WARNING: {name} is {st['background_images'] / len(got):.0%} background - check its class mapping")
        samples.extend(got)
    return samples, stats
