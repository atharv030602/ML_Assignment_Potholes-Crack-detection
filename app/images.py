"""Image decoding (with EXIF orientation and GPS), drawing masks, and privacy blur."""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageOps

# BGR colours: masks are coloured by type (pins on the map are coloured by severity).
CLASS_COLORS = {"pothole": (36, 94, 255), "crack": (255, 196, 0)}
_FALLBACK_COLOR = (180, 80, 255)


def decode_image(data: bytes, max_side: int) -> tuple[np.ndarray, tuple[int, int], tuple[float, float] | None]:
    """Return (BGR image downscaled to max_side, original (w, h) after rotation, EXIF GPS (lat, lon) or None)."""
    with Image.open(io.BytesIO(data)) as im:
        gps = exif_gps(im)
        if im.format == "JPEG":
            im.draft("RGB", (max_side, max_side))  # fast DCT-domain downscale of big phone photos
        im = ImageOps.exif_transpose(im).convert("RGB")
        size = im.size
        if max(size) > max_side:
            im.thumbnail((max_side, max_side), Image.BILINEAR)
        bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    return bgr, size, gps


def exif_gps(im: Image.Image) -> tuple[float, float] | None:
    try:
        gps = im.getexif().get_ifd(0x8825)  # GPSInfo
        if not gps or 2 not in gps or 4 not in gps:
            return None

        def to_deg(dms, ref):
            d, m, s = (float(x) for x in dms)
            v = d + m / 60 + s / 3600
            return -v if str(ref).upper() in ("S", "W") else v

        lat, lon = to_deg(gps[2], gps.get(1, "N")), to_deg(gps[4], gps.get(3, "E"))
        if lat == 0 and lon == 0 or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return None
        return round(lat, 7), round(lon, 7)
    except Exception:  # malformed EXIF is common; location is optional
        return None


def encode_jpeg(bgr: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def draw_detections(bgr: np.ndarray, dets, severities: list[str] | None = None) -> np.ndarray:
    """Photo with translucent masks, outlines and 'type confidence severity' labels."""
    h, w = bgr.shape[:2]
    out = bgr.copy()
    overlay = bgr.copy()
    for d in dets:
        overlay[d.mask.astype(bool)] = CLASS_COLORS.get(d.name, _FALLBACK_COLOR)
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)

    thick = max(2, round(max(h, w) / 450))
    font_scale = max(0.5, max(h, w) / 1500)
    for i, d in enumerate(dets):
        color = CLASS_COLORS.get(d.name, _FALLBACK_COLOR)
        contours, _ = cv2.findContours(d.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, thick, cv2.LINE_AA)
        label = f"{d.name} {d.confidence:.0%}"
        if severities:
            label += f" {severities[i]}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thick // 2))
        x1, y1 = int(d.box[0]), int(d.box[1])
        y_text = y1 - 6 if y1 - th - base - 6 > 0 else y1 + th + 6
        x1 = min(max(0, x1), max(0, w - tw - 8))
        cv2.rectangle(out, (x1, y_text - th - 4), (x1 + tw + 8, y_text + base), color, -1)
        cv2.putText(out, label, (x1 + 4, y_text - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0),
                    max(1, thick // 2), cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------------------------- privacy blur
_cascades: dict[str, cv2.CascadeClassifier] = {}
_DETECT_SIDE = 960


def _cascade(name: str) -> cv2.CascadeClassifier:
    if name not in _cascades:
        _cascades[name] = cv2.CascadeClassifier(cv2.data.haarcascades + name)
    return _cascades[name]


def blur_faces_and_plates(bgr: np.ndarray, protect_boxes=()) -> tuple[np.ndarray, int]:
    """Blur faces and number plates (OpenCV Haar cascades: fast on CPU, no extra model to ship).

    A region that mostly lies inside a detected defect is left alone: asphalt texture occasionally fools the plate
    cascade, and blurring the pothole would ruin the evidence photo.
    """
    if not hasattr(cv2, "CascadeClassifier"):  # OpenCV 5 moved Haar cascades out of the main package
        return bgr, 0
    h, w = bgr.shape[:2]
    # The cascades run on a copy at most _DETECT_SIDE px, about 1.7x faster on a 1280 px photo. On sample photos it
    # found the same faces as full size; 640 px was faster again but missed faces about 55 px tall.
    s = min(1.0, _DETECT_SIDE / max(h, w))
    small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    min_face = max(24, min(gray.shape) // 40)
    regions = []
    for name, kw in (
        ("haarcascade_frontalface_default.xml", dict(scaleFactor=1.1, minNeighbors=6, minSize=(min_face, min_face))),
        ("haarcascade_profileface.xml", dict(scaleFactor=1.1, minNeighbors=6, minSize=(min_face, min_face))),
        ("haarcascade_russian_plate_number.xml", dict(scaleFactor=1.1, minNeighbors=5, minSize=(48, 14))),
    ):
        found = _cascade(name).detectMultiScale(gray, **kw)
        regions.extend(tuple(round(v / s) for v in r) for r in (found if len(found) else []))

    out, n = bgr.copy(), 0
    for x, y, rw, rh in regions:
        area = rw * rh
        inside = 0.0
        for bx1, by1, bx2, by2 in protect_boxes:
            iw = max(0, min(x + rw, bx2) - max(x, bx1))
            ih = max(0, min(y + rh, by2) - max(y, by1))
            inside = max(inside, iw * ih / area)
        if inside > 0.5:
            continue
        pad = int(0.15 * max(rw, rh))
        x1, y1, x2, y2 = max(0, x - pad), max(0, y - pad), min(w, x + rw + pad), min(h, y + rh + pad)
        roi = out[y1:y2, x1:x2]
        small = cv2.resize(roi, (max(1, (x2 - x1) // 12), max(1, (y2 - y1) // 12)), interpolation=cv2.INTER_LINEAR)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST),
                                             (0, 0), 3)
        n += 1
    return out, n
