// YOLOv8-seg in the browser with ONNX Runtime Web (WebGPU, falling back to WebAssembly).
// Same steps as app/detector.py: letterbox -> model -> confidence filter -> class-aware NMS -> masks from the
// 32 prototypes (sigmoid(coef . proto) > 0.5, cropped to the box) at 1/4 of the input resolution.
"use strict";

class YoloSeg {
  constructor(session, opts) {
    this.session = session;
    this.imgsz = opts.imgsz;
    this.names = opts.names;
    this.conf = opts.conf ?? 0.35; // a number (every class) or { pothole: 0.35, crack: 0.25 }
    this.iou = opts.iou ?? 0.5;
    this.maxDet = opts.maxDet ?? 30;
    this.backend = opts.backend;
    const S = this.imgsz;
    this.input = document.createElement("canvas");
    this.input.width = S;
    this.input.height = S;
    this.ictx = this.input.getContext("2d", { willReadFrequently: true });
    this.buffer = new Float32Array(3 * S * S);
  }

  // Try WebGPU first (fast on recent phones), then multi-threaded WebAssembly.
  static async create(url, opts) {
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;
    const tries = opts.backends ? [...opts.backends] : [];
    if (!opts.backends) {
      if (navigator.gpu) tries.push("webgpu");
      tries.push("wasm");
    }
    let lastErr = null;
    for (const ep of tries) {
      try {
        const session = await ort.InferenceSession.create(url, { executionProviders: [ep], graphOptimizationLevel: "all" });
        const model = new YoloSeg(session, { ...opts, backend: ep });
        await model.warmup();
        return model;
      } catch (e) {
        lastErr = e;
        console.warn(`[yolo] ${ep} failed:`, e);
      }
    }
    throw lastErr;
  }

  release() {
    return this.session.release?.();
  }

  async warmup() {
    const S = this.imgsz;
    const t = new ort.Tensor("float32", new Float32Array(3 * S * S).fill(0.45), [1, 3, S, S]);
    await this.session.run({ [this.session.inputNames[0]]: t }); // compiles WebGPU shaders / allocates once
  }

  // source: video / canvas / image; sw, sh: its pixel size.
  async detect(source, sw, sh) {
    const S = this.imgsz;
    const t0 = performance.now();
    const r = Math.min(S / sh, S / sw);
    const nw = Math.round(sw * r), nh = Math.round(sh * r);
    const left = Math.round((S - nw) / 2 - 0.1), top = Math.round((S - nh) / 2 - 0.1);
    const ctx = this.ictx;
    ctx.fillStyle = "rgb(114,114,114)";
    ctx.fillRect(0, 0, S, S);
    ctx.drawImage(source, 0, 0, sw, sh, left, top, nw, nh);
    const px = ctx.getImageData(0, 0, S, S).data;
    const buf = this.buffer, plane = S * S;
    for (let i = 0, j = 0; i < plane; i++, j += 4) {
      buf[i] = px[j] / 255;
      buf[i + plane] = px[j + 1] / 255;
      buf[i + 2 * plane] = px[j + 2] / 255;
    }
    const t1 = performance.now();
    const out = await this.session.run({ [this.session.inputNames[0]]: new ort.Tensor("float32", buf, [1, 3, S, S]) });
    const t2 = performance.now();
    const outs = Object.values(out);
    const pred = outs.find((o) => o.dims.length === 3);
    const proto = outs.find((o) => o.dims.length === 4);
    const dets = this.postprocess(await pred.getData(), pred.dims, await proto.getData(), proto.dims, { r, left, top, nw, nh, sw, sh });
    const t3 = performance.now();
    return { dets, timing: { pre: t1 - t0, infer: t2 - t1, post: t3 - t2 } };
  }

  postprocess(p, pdims, protos, qdims, lb) {
    const [, C, N] = pdims;
    const [, nm, mh, mw] = qdims;
    const nc = C - 4 - nm;
    const S = this.imgsz;
    const thr = Array.from({ length: nc }, (_, c) =>
      typeof this.conf === "number" ? this.conf : this.conf[this.names[c]] ?? 0.35);
    const cand = [];
    for (let n = 0; n < N; n++) {
      let best = 0, cls = 0;
      for (let c = 0; c < nc; c++) {
        const s = p[(4 + c) * N + n];
        if (s > best) { best = s; cls = c; }
      }
      if (best < thr[cls]) continue;
      const cx = p[n], cy = p[N + n], w = p[2 * N + n], h = p[3 * N + n];
      cand.push({ n, cls, score: best, x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2 });
    }
    cand.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const d of cand) { // class-aware NMS
      if (keep.length >= this.maxDet) break;
      if (keep.every((k) => k.cls !== d.cls || iou(k, d) <= this.iou)) keep.push(d);
    }

    // Region of the prototype grid that shows the frame (without the grey letterbox padding).
    const sx = mw / S, sy = mh / S;
    const gx0 = Math.round(lb.left * sx), gy0 = Math.round(lb.top * sy);
    const gx1 = Math.round((lb.left + lb.nw) * sx), gy1 = Math.round((lb.top + lb.nh) * sy);
    const cw = gx1 - gx0, ch = gy1 - gy0;
    const plane = mh * mw;
    const coef = new Float32Array(nm);
    const dets = [];
    for (const d of keep) {
      for (let k = 0; k < nm; k++) coef[k] = p[(4 + nc + k) * N + d.n];
      const bx0 = Math.max(gx0, Math.floor(d.x1 * sx)), by0 = Math.max(gy0, Math.floor(d.y1 * sy));
      const bx1 = Math.min(gx1, Math.ceil(d.x2 * sx)), by1 = Math.min(gy1, Math.ceil(d.y2 * sy));
      const mask = new Uint8Array(cw * ch);
      let area = 0;
      for (let y = by0; y < by1; y++) {
        for (let x = bx0; x < bx1; x++) {
          let v = 0;
          const o = y * mw + x;
          for (let k = 0; k < nm; k++) v += coef[k] * protos[k * plane + o];
          if (v > 0) { mask[(y - gy0) * cw + (x - gx0)] = 1; area++; }
        }
      }
      if (!area) continue;
      // box -> frame pixels
      const fx = (v) => Math.min(lb.sw, Math.max(0, (v - lb.left) / lb.r));
      const fy = (v) => Math.min(lb.sh, Math.max(0, (v - lb.top) / lb.r));
      dets.push({
        cls: d.cls,
        name: this.names[d.cls] ?? String(d.cls),
        score: d.score,
        box: [fx(d.x1), fy(d.y1), fx(d.x2), fy(d.y2)],
        mask, mw: cw, mh: ch, // mask over the whole frame at prototype resolution
        areaFrac: area / (cw * ch),
      });
    }
    return dets;
  }
}

function iou(a, b) {
  const w = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const h = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = w * h;
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter + 1e-9);
}

// Paint all masks into one small canvas (prototype resolution); the caller scales it over the video.
function paintMasks(dets, canvas, colors) {
  if (!dets.length) return false;
  const { mw, mh } = dets[0];
  if (canvas.width !== mw || canvas.height !== mh) { canvas.width = mw; canvas.height = mh; }
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(mw, mh);
  for (const d of dets) {
    const hex = colors[d.name] || "#b450ff";
    const r = parseInt(hex.slice(1, 3), 16), g = parseInt(hex.slice(3, 5), 16), b = parseInt(hex.slice(5, 7), 16);
    for (let i = 0; i < d.mask.length; i++) {
      if (d.mask[i]) { const j = i * 4; img.data[j] = r; img.data[j + 1] = g; img.data[j + 2] = b; img.data[j + 3] = 120; }
    }
  }
  ctx.putImageData(img, 0, 0);
  return true;
}

// One detection's mask as a base64 PNG (white = damage), sent with the report so the server can draw it.
function maskToPNG(det) {
  const c = document.createElement("canvas");
  c.width = det.mw; c.height = det.mh;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(det.mw, det.mh);
  for (let i = 0; i < det.mask.length; i++) {
    const v = det.mask[i] ? 255 : 0, j = i * 4;
    img.data[j] = img.data[j + 1] = img.data[j + 2] = v;
    img.data[j + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return c.toDataURL("image/png").split(",")[1];
}
