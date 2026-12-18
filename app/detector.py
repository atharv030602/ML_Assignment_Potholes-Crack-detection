"""YOLOv8-seg inference with ONNX Runtime, so the server needs no PyTorch.

The steps mirror Ultralytics' own predictor:
1. letterbox the image to the model's fixed input size (grey 114 padding), RGB, 0-1, NCHW;
2. ``output0`` (1, 4 + nc + 32, N): box (cx, cy, w, h), class scores, 32 mask coefficients per candidate;
3. confidence filter (one threshold per class), class-aware NMS;
4. ``output1`` (1, 32, H/4, W/4) mask prototypes: mask = sigmoid(coefficients @ prototypes), padding removed,
   resized to the image, cropped to the box, thresholded at 0.5.

The phone page runs the same steps in JavaScript (``static/js/yolo.js``).
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Detection:
    class_id: int
    name: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in image pixels
    mask: np.ndarray = field(repr=False)  # uint8 {0, 1}, same height/width as the image
    area_frac: float = 0.0  # mask pixels / image pixels -> severity

    def polygons(self, epsilon: float = 1.0, min_area: float = 9.0) -> list[np.ndarray]:
        """Outer contours of the mask as (N, 2) pixel arrays, lightly simplified."""
        contours, _ = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in contours:
            if cv2.contourArea(c) < min_area:
                continue
            c = cv2.approxPolyDP(c, epsilon, True)
            if len(c) >= 3:
                polys.append(c.reshape(-1, 2).astype(np.float32))
        return polys


def letterbox(img: np.ndarray, size: tuple[int, int]):
    """Resize keeping aspect ratio and pad to ``size`` (h, w). Returns image, scale, (left, top, new_w, new_h)."""
    h, w = img.shape[:2]
    H, W = size
    r = min(H / h, W / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (W - nw) / 2, (H - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, (left, top, nw, nh)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        w = (np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])).clip(0)
        h = (np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])).clip(0)
        inter = w * h
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


class SegModel:
    def __init__(self, path: Path, conf: float | dict[str, float] = 0.35, iou: float = 0.5, max_det: int = 50,
                 threads: int = 0):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads > 0:  # 0 = one thread per core. On a small CPU share, extra threads only fight for it.
            opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.path = Path(path)
        self.iou, self.max_det = iou, max_det

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        meta = self.session.get_modelmeta().custom_metadata_map  # written by Ultralytics' exporter
        h, w = inp.shape[2], inp.shape[3]
        if not isinstance(h, int) or not isinstance(w, int):  # dynamic export: fall back to the training size
            h, w = ast.literal_eval(meta.get("imgsz", "[640, 640]"))
        self.imgsz = (int(h), int(w))
        names = ast.literal_eval(meta["names"]) if "names" in meta else {}
        self.names = {int(k): str(v) for k, v in names.items()}
        self.metadata = dict(meta)
        self.conf = self.thresholds(conf)  # class name -> confidence threshold

    def thresholds(self, conf: float | dict[str, float] | None) -> dict[str, float]:
        """Class name -> confidence threshold. ``conf`` is None (this model's defaults), a number (every class) or a
        dict (classes it leaves out keep their default)."""
        base = getattr(self, "conf", {})
        if conf is None:
            return dict(base)
        if not isinstance(conf, dict):
            conf = dict.fromkeys(self.names.values(), conf)
        return {n: float(conf.get(n, base.get(n, 0.35))) for n in self.names.values()}

    def info(self) -> dict:
        return {
            "file": self.path.name,
            "imgsz": list(self.imgsz),
            "classes": [self.names[k] for k in sorted(self.names)],
            "conf_threshold": self.conf.get("pothole", min(self.conf.values(), default=0.35)),
            "conf_thresholds": self.conf,
            "iou_threshold": self.iou,
        }

    def predict(self, bgr: np.ndarray, conf: float | dict[str, float] | None = None) -> tuple[list[Detection], dict]:
        t0 = time.perf_counter()
        h0, w0 = bgr.shape[:2]
        img, r, pad = letterbox(bgr, self.imgsz)
        x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        t1 = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: x})
        t2 = time.perf_counter()
        pred = next(o for o in outputs if o.ndim == 3)[0]
        protos = next(o for o in outputs if o.ndim == 4)[0]
        dets = self._postprocess(pred, protos, (h0, w0), r, pad, self.thresholds(conf))
        t3 = time.perf_counter()
        timing = {
            "preprocess_ms": round((t1 - t0) * 1e3, 1),
            "inference_ms": round((t2 - t1) * 1e3, 1),
            "postprocess_ms": round((t3 - t2) * 1e3, 1),
        }
        return dets, timing

    def _postprocess(self, pred, protos, shape0, r, pad, conf_thr: dict[str, float]) -> list[Detection]:
        h0, w0 = shape0
        left, top, nw, nh = pad
        nm, mh, mw = protos.shape
        pred = pred.T  # (N, 4 + nc + nm)
        nc = pred.shape[1] - 4 - nm
        scores = pred[:, 4 : 4 + nc]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        thr = np.array([conf_thr.get(self.names.get(c, str(c)), 0.35) for c in range(nc)], np.float32)
        keep = conf >= thr[cls]
        if not keep.any():
            return []
        pred, cls, conf = pred[keep], cls[keep], conf[keep]

        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        # Class-aware NMS: shift each class into its own coordinate range so boxes of different classes never
        # suppress each other (a crack running into a pothole is two defects).
        order = nms(boxes + cls[:, None] * 4096.0, conf, self.iou)[: self.max_det]
        boxes, cls, conf, coeffs = boxes[order], cls[order], conf[order], pred[order, 4 + nc :]

        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / r).clip(0, w0)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / r).clip(0, h0)

        logits = (coeffs @ protos.reshape(nm, -1)).reshape(-1, mh, mw)
        H, W = self.imgsz
        sy, sx = mh / H, mw / W  # prototype grid is 1/4 of the network input
        y0, y1 = int(round(top * sy)), int(round((top + nh) * sy))
        x0, x1 = int(round(left * sx)), int(round((left + nw) * sx))

        dets = []
        for i in range(len(order)):
            up = cv2.resize(logits[i, y0:y1, x0:x1], (w0, h0), interpolation=cv2.INTER_LINEAR)
            bx1, by1 = int(np.floor(boxes[i, 0])), int(np.floor(boxes[i, 1]))
            bx2, by2 = int(np.ceil(boxes[i, 2])), int(np.ceil(boxes[i, 3]))
            mask = np.zeros((h0, w0), np.uint8)
            mask[by1:by2, bx1:bx2] = up[by1:by2, bx1:bx2] > 0  # logit > 0  <=>  sigmoid > 0.5
            area = int(mask.sum())
            if area == 0:
                continue  # a box without a mask is not a segmentation result
            c = int(cls[i])
            dets.append(
                Detection(
                    class_id=c,
                    name=self.names.get(c, str(c)),
                    confidence=float(conf[i]),
                    box=tuple(float(v) for v in boxes[i]),
                    mask=mask,
                    area_frac=area / (h0 * w0),
                )
            )
        return dets


def _from_mask(class_id: int, name: str, confidence: float, mask: np.ndarray) -> Detection | None:
    area = int(mask.sum())
    if area == 0:
        return None
    ys, xs = np.nonzero(mask)
    box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    return Detection(class_id, name, float(confidence), box, mask, area / mask.size)


def detection_from_mask_png(
    class_id: int, name: str, confidence: float, png: bytes, shape: tuple[int, int]
) -> Detection | None:
    """Rebuild a Detection from the low-resolution mask image the phone sends (prototype resolution, whole frame)."""
    small = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if small is None:
        raise ValueError("mask_png is not a PNG image")
    h, w = shape
    up = cv2.resize((small > 127).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return _from_mask(class_id, name, confidence, (up > 0.5).astype(np.uint8))


def detection_from_polygons(
    class_id: int, name: str, confidence: float, polygons: list, shape: tuple[int, int]
) -> Detection | None:
    """Rebuild a Detection from normalised polygons sent by the phone (it ran the model on-device)."""
    h, w = shape
    pts = []
    for poly in polygons:
        arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        if len(arr) >= 3:
            pts.append(np.round(arr.clip(0, 1) * [w, h]).astype(np.int32))
    if not pts:
        return None
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, pts, 1)
    return _from_mask(class_id, name, confidence, mask)
