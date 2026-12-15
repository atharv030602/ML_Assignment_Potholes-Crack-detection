"""Convert binary crack masks into YOLO-seg polygons.

Why this needs care
-------------------
* Cracks are thin (1-5 px). YOLOv8-seg predicts masks at 1/4 of the input resolution (160x160 for a 640 input), and
  the ground-truth mask is downsampled to that size for the loss. A 2 px crack mostly vanishes there, so the model
  would be trained on almost-empty targets. We therefore *dilate* the crack mask by a few pixels (measured at the
  640 px training scale) before tracing it. The model learns "crack region", which is what we need for reporting.
* Crack annotations are often broken into many tiny fragments. A small morphological *closing* joins fragments of the
  same crack, so one physical crack becomes one instance instead of dozens.
* Crack networks (alligator cracking) enclose islands of intact asphalt. YOLO polygons cannot have holes, and tracing
  only the outer contour would label the enclosed asphalt as crack. We splice every significant hole into its outer
  ring with a zero-width bridge; OpenCV's ``fillPoly`` (used by Ultralytics to rasterise labels) then leaves the hole
  empty.

All size parameters are given in pixels *at the training resolution* (long side = ``train_size``) and converted to
the native image resolution internally, so datasets with different image sizes get the same treatment.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MaskConversionConfig:
    train_size: int = 640  # long side used for training
    dilate_radius: float = 2.0  # px at train scale added on each side of a crack
    close_diameter: float = 7.0  # px at train scale; gaps up to roughly this size are bridged
    min_area: float = 40.0  # px^2 at train scale; smaller components are dropped as noise
    min_hole_area: float = 25.0  # px^2 at train scale; smaller holes are filled
    epsilon: float = 0.7  # px at train scale; polygon simplification tolerance


def binarize(mask: np.ndarray) -> np.ndarray:
    """Return a uint8 {0,1} mask from 0/255, 0/1 or anti-aliased label images."""
    if mask.ndim == 3:
        mask = mask.max(axis=2)
    thr = 127 if mask.max() > 1 else 0
    return (mask > thr).astype(np.uint8)


def _disk(diameter_px: float) -> np.ndarray:
    d = max(1, int(round(diameter_px)))
    if d % 2 == 0:
        d += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def preprocess_mask(mask01: np.ndarray, cfg: MaskConversionConfig) -> np.ndarray:
    """Close small gaps and widen thin cracks. Input/Output: uint8 {0,1} at native resolution."""
    h, w = mask01.shape
    to_native = max(h, w) / cfg.train_size  # native px per train px
    out = mask01
    if cfg.close_diameter > 0:
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, _disk(cfg.close_diameter * to_native))
    if cfg.dilate_radius > 0:
        out = cv2.dilate(out, _disk(2 * cfg.dilate_radius * to_native + 1))
    return out


def _splice_holes(outer: np.ndarray, holes: list[np.ndarray]) -> np.ndarray:
    """Join hole rings into the outer ring through zero-width bridges (nearest point pairs)."""
    poly = outer
    for hole in holes:
        d = ((poly[:, None, :].astype(np.float64) - hole[None, :, :]) ** 2).sum(-1)
        i, j = np.unravel_index(int(d.argmin()), d.shape)
        ring = np.roll(hole, -j, axis=0)
        poly = np.concatenate([poly[: i + 1], ring, ring[:1], poly[i:]], axis=0)
    return poly


def mask_to_polygons(mask: np.ndarray, cfg: MaskConversionConfig = MaskConversionConfig()) -> list[np.ndarray]:
    """Convert a label mask to a list of polygons (each an (N, 2) float array of native pixel coordinates)."""
    m = preprocess_mask(binarize(mask), cfg)
    h, w = m.shape
    to_native = max(h, w) / cfg.train_size
    area_scale = to_native**2
    contours, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]
    eps = cfg.epsilon * to_native

    polygons: list[np.ndarray] = []
    for idx, (cnt, (_nxt, _prv, child, parent)) in enumerate(zip(contours, hierarchy)):
        if parent != -1:  # holes are handled with their outer contour
            continue
        if cv2.contourArea(cnt) < cfg.min_area * area_scale:
            continue
        outer = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(outer) < 3:
            continue
        holes = []
        c = child
        while c != -1:
            hole_cnt = contours[c]
            if cv2.contourArea(hole_cnt) >= cfg.min_hole_area * area_scale:
                hole = cv2.approxPolyDP(hole_cnt, eps, True).reshape(-1, 2)
                if len(hole) >= 3:
                    holes.append(hole)
            c = hierarchy[c][0]  # next sibling
        polygons.append(_splice_holes(outer, holes).astype(np.float32))
    return polygons


def rasterize(polygons: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Rasterise polygons exactly like Ultralytics does (cv2.fillPoly per instance) for QA checks."""
    out = np.zeros(shape, np.uint8)
    for p in polygons:
        inst = np.zeros(shape, np.uint8)
        cv2.fillPoly(inst, [np.round(p).astype(np.int32)], 1)
        out |= inst
    return out


def polygon_area(poly: np.ndarray) -> float:
    """Shoelace area; spliced holes (opposite orientation) are subtracted automatically."""
    x, y = poly[:, 0].astype(np.float64), poly[:, 1].astype(np.float64)
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
