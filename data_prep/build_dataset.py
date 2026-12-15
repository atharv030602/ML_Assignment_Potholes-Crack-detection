"""Build the unified 2-class YOLO-seg dataset (pothole, crack).

    python -m data_prep.build_dataset --raw raw --out datasets/road_damage

Order of operations — the split happens before anything that could leak test images into training:

 1. Load every source into common ``Sample`` records (format conversion only; see ``sources.py``).
 2. Find near-duplicate images across *all* sources with a perceptual hash, and merge them with the photo-level groups
    (Roboflow augmentation copies of one photo, CRACK500 / DeepCrack crops of one photo) into split units.
 3. Data selection: optional per-source caps and a cap on background (no-defect) images.
 4. **70 / 20 / 10 split by unit**, stratified per source.  The test set is frozen from here on.
 5. In val/test, keep one image per Roboflow photo group (augmented copies would inflate the evaluation).
 6. Write images + labels, ``data.yaml``, the split manifest, statistics, severity thresholds and label previews.

Training-time augmentation happens later inside Ultralytics, on the train split only.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .mask_to_polygons import MaskConversionConfig, polygon_area
from .sources import CLASSES, CRACK, POTHOLE, SOURCES, Sample, load_all

SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}


# --------------------------------------------------------------------------------------------- dedup / grouping
class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def _hamming(a: np.uint64, b: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(b, a).view(np.uint8).reshape(len(b), 8)
    return _POPCOUNT8[x].sum(1)


def perceptual_hashes(samples: list[Sample]) -> np.ndarray:
    import imagehash

    out = np.zeros(len(samples), np.uint64)
    for i, s in enumerate(samples):
        with Image.open(s.image) as im:
            h = imagehash.phash(im.convert("L"))
        out[i] = np.uint64(int(str(h), 16))
    return out


def build_units(samples: list[Sample], hashes: np.ndarray, max_dist: int) -> tuple[list[int], list[tuple]]:
    """Return unit id per sample, plus the list of cross-group near-duplicate pairs found."""
    uf = UnionFind(len(samples))
    first_of_group: dict[str, int] = {}
    for i, s in enumerate(samples):
        if s.group in first_of_group:
            uf.union(i, first_of_group[s.group])
        else:
            first_of_group[s.group] = i
    dup_pairs = []
    for i in range(len(samples) - 1):
        d = _hamming(hashes[i], hashes[i + 1 :])
        for j in np.nonzero(d <= max_dist)[0] + i + 1:
            if samples[i].group != samples[j].group:
                dup_pairs.append((i, int(j), int(d[j - i - 1])))
            uf.union(i, int(j))
    return [uf.find(i) for i in range(len(samples))], dup_pairs


# --------------------------------------------------------------------------------------------- split
def assign_splits(units: dict[int, list[int]], samples: list[Sample], rng: random.Random) -> dict[int, str]:
    """Greedy group split per source: biggest units first, each to the split furthest below its target share."""
    by_source: dict[str, list[int]] = defaultdict(list)
    for uid, idxs in units.items():
        major = Counter(samples[i].source for i in idxs).most_common(1)[0][0]
        by_source[major].append(uid)
    assignment = {}
    for source in sorted(by_source):
        uids = sorted(by_source[source])
        rng.shuffle(uids)
        uids.sort(key=lambda u: -len(units[u]))  # stable: equal sizes keep the random order
        total = sum(len(units[u]) for u in uids)
        filled = dict.fromkeys(SPLITS, 0)
        for u in uids:
            split = max(SPLITS, key=lambda s: RATIOS[s] * total - filled[s])
            assignment[u] = split
            filled[split] += len(units[u])
    return assignment


# --------------------------------------------------------------------------------------------- writing
def label_lines(s: Sample) -> list[str]:
    return [f"{c} " + " ".join(f"{v:.6f}" for v in poly.reshape(-1)) for c, poly in s.polygons]


def _placeholder(tile, text: str) -> np.ndarray:
    img = np.full((tile[1], tile[0], 3), 60, np.uint8)
    cv2.putText(img, text, (10, tile[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    return img


def draw_preview(samples: list[Sample], path: Path, per_source: int, rng: random.Random, tile=(320, 240)):
    """One row per source with labelled examples. A source with no labelled instances is shown with a red warning
    instead of a silent black row, so a broken class mapping is visible at a glance."""
    colours = {POTHOLE: (0, 80, 255), CRACK: (255, 200, 0)}
    rows = []
    for source in sorted({s.source for s in samples}):
        labelled = [s for s in samples if s.source == source and s.polygons]
        pool = labelled or [s for s in samples if s.source == source]
        tiles = []
        for s in rng.sample(pool, min(per_source, len(pool))):
            img = cv2.imread(str(s.image))
            if img is None:
                tiles.append(_placeholder(tile, f"unreadable: {s.image.name[:28]}"))
                continue
            overlay = img.copy()
            for c, poly in s.polygons:
                pts = np.round(poly * [s.width, s.height]).astype(np.int32)
                cv2.fillPoly(overlay, [pts], colours[c])
                cv2.polylines(img, [pts], True, colours[c], 2)
            img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
            img = cv2.resize(img, tile)
            cv2.putText(img, source, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            if not labelled:
                cv2.putText(img, "NO LABELLED INSTANCES", (6, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            tiles.append(img)
        if len(tiles) < per_source:
            print(f"[preview] WARNING: {source} has {len(labelled)} labelled train images (preview needs {per_source})")
        tiles += [_placeholder(tile, f"{source}: no more samples")] * (per_source - len(tiles))
        rows.append(np.hstack(tiles))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("raw"))
    ap.add_argument("--out", type=Path, default=Path("datasets/road_damage"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--phash-dist", type=int, default=4, help="max Hamming distance (of 64 bits) for near-duplicates")
    ap.add_argument("--cap", nargs="*", default=[], help="per-source image caps, e.g. crack500=1500")
    ap.add_argument("--max-background-frac", type=float, default=0.10)
    ap.add_argument("--manifest", type=Path, default=Path("data_prep/split_manifest.csv"))
    ap.add_argument("--docs", type=Path, default=Path("docs"))
    ap.add_argument("--thresholds", type=Path, default=Path("app/severity_thresholds.json"))
    ap.add_argument("--dilate-radius", type=float, default=MaskConversionConfig.dilate_radius)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # 1. load ---------------------------------------------------------------------------------------------
    cfg = MaskConversionConfig(dilate_radius=args.dilate_radius)
    samples, source_stats = load_all(args.raw, cfg)
    if not samples:
        raise SystemExit(f"no data found under {args.raw}; run data_prep.download first")
    samples.sort(key=lambda s: (s.source, str(s.image)))  # deterministic order

    # 2. near-duplicates + photo groups -> split units -------------------------------------------------------
    print(f"[dedup] hashing {len(samples)} images ...")
    hashes = perceptual_hashes(samples)
    unit_of, dup_pairs = build_units(samples, hashes, args.phash_dist)
    cross_source = sum(1 for i, j, _ in dup_pairs if samples[i].source != samples[j].source)
    print(f"[dedup] {len(dup_pairs)} near-duplicate pairs across photo groups ({cross_source} across sources)")

    # 3. selection: caps ---------------------------------------------------------------------------------------
    units: dict[int, list[int]] = defaultdict(list)
    for i, u in enumerate(unit_of):
        units[u].append(i)
    caps = {k: int(v) for k, v in (c.split("=") for c in args.cap)}
    dropped_by_cap = Counter()
    for source, cap in caps.items():
        uids = sorted(u for u, idx in units.items() if samples[idx[0]].source == source)
        rng.shuffle(uids)
        kept = 0
        for u in uids:
            if kept + len(units[u]) > cap:
                dropped_by_cap[source] += len(units.pop(u))
            else:
                kept += len(units[u])
    bg_units = sorted(u for u, idx in units.items() if all(samples[i].is_background for i in idx))
    n_total = sum(len(v) for v in units.values())
    n_bg = sum(len(units[u]) for u in bg_units)
    max_bg = int(args.max_background_frac * (n_total - n_bg) / (1 - args.max_background_frac))
    rng.shuffle(bg_units)
    while n_bg > max_bg and bg_units:
        u = bg_units.pop()
        n_bg -= len(units[u])
        dropped_by_cap["background"] += len(units.pop(u))
    if dropped_by_cap:
        print(f"[select] dropped by caps: {dict(dropped_by_cap)}")

    # 4. split -------------------------------------------------------------------------------------------------
    unit_split = assign_splits(units, samples, rng)
    split_of = {i: unit_split[u] for u, idxs in units.items() for i in idxs}

    # 5. one image per Roboflow photo group in val/test --------------------------------------------------------
    seen_eval_groups, dropped_eval_copies = set(), 0
    for i in sorted(split_of):
        s = samples[i]
        if split_of[i] != "train" and s.roboflow_augmented:
            if s.group in seen_eval_groups:
                del split_of[i]
                dropped_eval_copies += 1
            else:
                seen_eval_groups.add(s.group)
    print(f"[split] removed {dropped_eval_copies} Roboflow augmentation copies from val/test")

    # 6. write -------------------------------------------------------------------------------------------------
    if args.out.exists():
        shutil.rmtree(args.out)
    for sp in SPLITS:
        (args.out / "images" / sp).mkdir(parents=True)
        (args.out / "labels" / sp).mkdir(parents=True)

    used_names, manifest_rows = set(), []
    for i in sorted(split_of):
        s, sp = samples[i], split_of[i]
        name = f"{s.source}__{s.image.stem}"
        k = 1
        while name in used_names:
            name, k = f"{s.source}__{s.image.stem}_{k}", k + 1
        used_names.add(name)
        shutil.copy2(s.image, args.out / "images" / sp / f"{name}{s.image.suffix.lower()}")
        (args.out / "labels" / sp / f"{name}.txt").write_text("\n".join(label_lines(s)))
        manifest_rows.append(
            [f"{name}{s.image.suffix.lower()}", sp, s.source, s.group, unit_of[i], s.count(POTHOLE), s.count(CRACK)]
        )

    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n  0: {CLASSES[0]}\n  1: {CLASSES[1]}\n"
    )
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "split", "source", "group", "unit", "potholes", "cracks"])
        w.writerows(manifest_rows)

    # statistics ------------------------------------------------------------------------------------------------
    table = defaultdict(Counter)
    for i, sp in split_of.items():
        s = samples[i]
        for key in (sp, f"{sp}/{s.source}"):
            table[key]["images"] += 1
            table[key]["background"] += s.is_background
            table[key]["pothole_inst"] += s.count(POTHOLE)
            table[key]["crack_inst"] += s.count(CRACK)
            table[key]["pothole_imgs"] += s.count(POTHOLE) > 0
            table[key]["crack_imgs"] += s.count(CRACK) > 0
    n_kept = len(split_of)

    # Severity thresholds: tertiles of instance area / image area on the TRAIN split only.
    areas = defaultdict(list)
    for i, sp in split_of.items():
        if sp == "train":
            for c, poly in samples[i].polygons:
                areas[CLASSES[c]].append(polygon_area(poly))  # normalised coords -> fraction of image
    thresholds = {
        cls: {
            "minor_max": round(float(np.percentile(v, 100 / 3)), 5),
            "moderate_max": round(float(np.percentile(v, 200 / 3)), 5),
            "n_train_instances": len(v),
            "median": round(float(np.median(v)), 5),
        }
        for cls, v in areas.items()
    }
    thresholds["_note"] = (
        "severity = mask area / frame area; minor <= minor_max < moderate <= moderate_max < severe. "
        "Tertiles of training-set instance areas; recalibrate with field frames if needed."
    )
    args.thresholds.parent.mkdir(parents=True, exist_ok=True)
    args.thresholds.write_text(json.dumps(thresholds, indent=2))

    stats = {
        "seed": args.seed,
        "ratios": RATIOS,
        "sources": source_stats,
        "near_duplicate_pairs": len(dup_pairs),
        "near_duplicate_pairs_cross_source": cross_source,
        "dropped_by_caps": dict(dropped_by_cap),
        "dropped_eval_augmentation_copies": dropped_eval_copies,
        "mask_conversion": cfg.__dict__,
        "table": {k: dict(v) for k, v in sorted(table.items())},
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))

    md = ["# Dataset statistics (generated by `data_prep/build_dataset.py`)", ""]
    md += [f"Seed {args.seed}. Split 70/20/10 by photo group, stratified per source, before any augmentation.", ""]
    md += ["| split | images | share | background | pothole imgs | pothole inst | crack imgs | crack inst |"]
    md += ["|---|---|---|---|---|---|---|---|"]
    for sp in SPLITS:
        t = table[sp]
        md += [
            f"| **{sp}** | {t['images']} | {t['images'] / n_kept:.1%} | {t['background']} | {t['pothole_imgs']} | "
            f"{t['pothole_inst']} | {t['crack_imgs']} | {t['crack_inst']} |"
        ]
    md += ["", "| split / source | images | pothole inst | crack inst | background |", "|---|---|---|---|---|"]
    for key in sorted(k for k in table if "/" in k):
        t = table[key]
        md += [f"| {key} | {t['images']} | {t['pothole_inst']} | {t['crack_inst']} | {t['background']} |"]
    md += ["", "## Sources", "", "| key | dataset | licence | loader notes |", "|---|---|---|---|"]
    for key, st in source_stats.items():
        notes = ", ".join(f"{k}={v}" for k, v in st.items())
        md += [f"| {key} | [{SOURCES[key]['name']}]({SOURCES[key]['url']}) | {SOURCES[key]['licence']} | {notes} |"]
    md += [
        "",
        "## Cleaning",
        "",
        f"* Near-duplicate image pairs (pHash distance <= {args.phash_dist}) across photo groups: {len(dup_pairs)} "
        f"({cross_source} across sources) — merged into one split unit each.",
        f"* Images dropped by caps: {dict(dropped_by_cap) or 'none'}.",
        f"* Roboflow augmentation copies removed from val/test: {dropped_eval_copies}.",
        "",
        "## Severity thresholds (train split, mask area / image area)",
        "",
        "| class | minor <= | moderate <= | severe > | median | instances |",
        "|---|---|---|---|---|---|",
    ]
    for cls, t in thresholds.items():
        if not cls.startswith("_"):
            md += [
                f"| {cls} | {t['minor_max']:.4f} | {t['moderate_max']:.4f} | {t['moderate_max']:.4f} | "
                f"{t['median']:.4f} | {t['n_train_instances']} |"
            ]
    md += ["", "![label preview](label_preview.jpg)"]
    args.docs.mkdir(parents=True, exist_ok=True)
    (args.docs / "dataset_stats.md").write_text("\n".join(md) + "\n")

    train_samples = [samples[i] for i, sp in split_of.items() if sp == "train"]
    draw_preview(train_samples, args.docs / "label_preview.jpg", per_source=4, rng=random.Random(args.seed))

    print("\n".join(md[:9]))
    print(f"\nwrote {n_kept} images -> {args.out.resolve()}")


if __name__ == "__main__":
    main()
