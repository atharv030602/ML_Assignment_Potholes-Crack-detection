// Live phone page: camera -> YOLOv8-seg on the phone -> masks on screen -> tracker -> one GPS report per defect.
"use strict";

const $ = (id) => document.getElementById(id);
const video = $("video");
const overlay = $("overlay");
const frame = document.createElement("canvas"); // current camera frame at full resolution = the report photo
const fctx = frame.getContext("2d", { willReadFrequently: false });
const maskCanvas = document.createElement("canvas");
const RANK = { minor: 0, moderate: 1, severe: 2 };

// Duplicate control on the phone. The server merges again by distance (app/reports.py).
const TRACK = {
  iou: 0.15, // boxes in consecutive frames overlapping this much are the same defect
  confirmHits: 3, // a defect must be seen in 3 frames before it is reported: single-frame flickers never alert
  maxMisses: 6, // a track survives ~1 s of missed frames (motion blur, a passing foot)
  cooldownS: 60, // a new track of the same type within cooldownM metres of a report sent
  cooldownM: 8, //   in the last cooldownS seconds is the same defect seen again -> not re-reported
  maxFixAgeS: 15, // an older fix is refreshed before use (phones send no updates while standing still)
};
const MIN_FPS = 5;

const S = {
  cfg: null, models: [], modelInfo: null, model: null, mode: "phone", running: false, stream: null,
  fix: null, watchId: null, wakeLock: null,
  tracks: [], nextId: 1, recent: [], waitingForFix: [],
  sent: 0, queued: 0, fps: 0, frames: 0, modelFrames: 0, modelStart: 0, inferMs: [], started: 0,
};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const status = (t) => ($("loadStatus").textContent = t);
const uuid = () => (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(16).slice(2)}`);

function log(html) {
  const li = document.createElement("li");
  li.innerHTML = html;
  const ul = $("log");
  ul.prepend(li);
  while (ul.children.length > 4) ul.lastChild.remove();
  setTimeout(() => li.remove(), 12000);
}

function haversine(lat1, lon1, lat2, lon2) {
  const R = 6371008.8, rad = Math.PI / 180;
  const dp = (lat2 - lat1) * rad, dl = (lon2 - lon1) * rad;
  const a = Math.sin(dp / 2) ** 2 + Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(dl / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(Math.min(1, a)));
}

function severityOf(name, area) {
  const t = S.cfg?.severity?.thresholds?.[name] || { minor_max: 0.02, moderate_max: 0.08 };
  return area <= t.minor_max ? "minor" : area <= t.moderate_max ? "moderate" : "severe";
}

// Same rule as app/severity.py: a pothole by its own mask, cracks by all cracks in the frame together (union of
// their masks, which all cover the whole frame at the same resolution).
function setSeverities(dets) {
  const combined = S.cfg?.severity?.combined || ["crack"];
  const areas = {};
  for (const name of combined) {
    const same = dets.filter((d) => d.name === name);
    if (same.length < 2) continue;
    let on = 0;
    for (let i = 0, n = same[0].mask.length; i < n; i++) if (same.some((d) => d.mask[i])) on++;
    areas[name] = on / same[0].mask.length;
  }
  for (const d of dets) d.severity = severityOf(d.name, areas[d.name] ?? d.areaFrac);
}

// Confidence thresholds from the two sliders.
const thresholds = () => ({ pothole: Number($("conf").value), crack: Number($("confCrack").value) });

// ------------------------------------------------------------------------------------------ offline queue
// Reports that could not be sent (no network, server down) wait in IndexedDB and are retried. The server ignores
// a client_id it has already stored, so a retry can never create a second report.
const Q = {
  db: null,
  open() {
    return new Promise((res, rej) => {
      const r = indexedDB.open("roadwatch", 1);
      r.onupgradeneeded = () => r.result.createObjectStore("queue", { keyPath: "id" });
      r.onsuccess = () => res((this.db = r.result));
      r.onerror = () => rej(r.error);
    });
  },
  op(mode, fn) {
    return new Promise((res, rej) => {
      if (!this.db) return res(mode === "readonly" ? [] : null);
      const req = fn(this.db.transaction("queue", mode).objectStore("queue"));
      req.onsuccess = () => res(req.result);
      req.onerror = () => rej(req.error);
    });
  },
  put: (item) => Q.op("readwrite", (s) => s.put(item)),
  del: (id) => Q.op("readwrite", (s) => s.delete(id)),
  all: () => Q.op("readonly", (s) => s.getAll()),
  count: () => Q.op("readonly", (s) => s.count()),
};

async function post(item) {
  const fd = new FormData();
  fd.append("photo", item.blob, "frame.jpg");
  fd.append("meta", JSON.stringify(item.meta));
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 15000);
  try {
    const res = await fetch("/api/reports", { method: "POST", body: fd, signal: ctrl.signal });
    if (res.ok) return res.json();
    const err = new Error(`server answered ${res.status}`);
    err.permanent = res.status >= 400 && res.status < 500 && ![408, 429].includes(res.status);
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

async function send(item) {
  if (!navigator.onLine) return enqueue(item);
  try {
    onResult(await post(item), item);
  } catch (e) {
    if (e.permanent) log(`Report rejected: ${esc(e.message)}`);
    else await enqueue(item);
  }
}

async function enqueue(item) {
  await Q.put({ id: item.id, meta: item.meta, blob: item.blob });
  await updateNet();
  log(`No connection — ${esc(item.meta.detections[0].class)} saved on the phone, will be sent later`);
}

let flushing = false;
async function flush() {
  if (flushing || !navigator.onLine) return;
  flushing = true;
  try {
    for (const item of await Q.all()) {
      try {
        onResult(await post(item), item, true);
        await Q.del(item.id);
      } catch (e) {
        if (!e.permanent) break; // still offline: try again later
        await Q.del(item.id);
      }
    }
  } finally {
    flushing = false;
    updateNet();
  }
}
window.addEventListener("online", flush);
setInterval(flush, 10000);

function onResult(data, item, fromQueue = false) {
  for (const r of data.results) {
    const rep = r.report;
    if (r.status === "created") {
      S.sent++;
      const age = (Date.now() - item.meta.captured_at) / 1000;
      log(`✓ <b>${esc(rep.type)}</b> ${badge(rep.severity)} on the map (#${rep.id})${fromQueue ? " from offline queue" : ` · ${age.toFixed(1)} s`}`);
      toast(`Reported ${esc(rep.type)} ${badge(rep.severity)}`, 2000);
    } else if (r.status === "merged") {
      log(`↻ ${esc(rep.type)} #${rep.id} already on the map — merged (${rep.sightings}×, ${esc(rep.severity)})`);
    }
  }
  updateNet();
}

async function updateNet() {
  S.queued = await Q.count().catch(() => 0);
  const el = $("net");
  el.textContent = `${S.sent} reported${S.queued ? ` · ${S.queued} queued` : ""}${navigator.onLine ? "" : " · offline"}`;
  el.className = "pill " + (S.queued || !navigator.onLine ? "bad" : "");
}
window.addEventListener("offline", updateNet);

// ------------------------------------------------------------------------------------------ reporting
const toJpeg = (canvas, quality = 0.85) => new Promise((res) => canvas.toBlob(res, "image/jpeg", quality));

function deviceInfo() {
  const engine = S.mode === "phone" ? `${S.model.backend} ${S.modelInfo.name}` : `server ${S.serverModel || ""}`;
  return `${engine} ${S.fps.toFixed(1)} FPS`;
}

// Called synchronously from the frame loop, so the photo and masks are exactly what was on screen.
function submit(track, dets, isUpgrade) {
  const item = {
    id: uuid(),
    name: track.name,
    capturedAt: Date.now(),
    blob: toJpeg(frame), // toBlob snapshots the canvas now; encoding finishes later
    dets: dets.filter((d) => d.name === track.name)
      .map((d) => ({ class: d.name, confidence: Math.round(d.score * 1e4) / 1e4, mask_png: maskToPNG(d) })),
    isUpgrade,
  };
  const fix = S.fix;
  if (!fix) {
    S.waitingForFix.push(item);
    log(`${esc(track.name)} found — waiting for GPS…`);
  } else if ((Date.now() - fix.t) / 1000 > TRACK.maxFixAgeS) {
    freshFix().then((f) => dispatch(item, f || fix));
  } else {
    dispatch(item, fix);
  }
}

function setFix(p) {
  S.fix = { lat: p.coords.latitude, lon: p.coords.longitude, acc: p.coords.accuracy, t: Date.now() };
  $("gps").textContent = `GPS ±${Math.round(p.coords.accuracy)} m`;
  $("gps").className = "pill " + (p.coords.accuracy <= 20 ? "ok" : "bad");
  return S.fix;
}

// One-off position request; resolves null if the phone cannot answer within 4 s.
function freshFix() {
  return new Promise((res) => navigator.geolocation.getCurrentPosition(
    (p) => res(setFix(p)), () => res(null), { enableHighAccuracy: true, maximumAge: 2000, timeout: 4000 }));
}

async function dispatch(item, fix) {
  if (!item.isUpgrade) {
    const radius = Math.min(Math.max(TRACK.cooldownM, fix.acc || 0), 20);
    const dup = S.recent.find((r) => r.name === item.name && item.capturedAt - r.t < TRACK.cooldownS * 1000 &&
      haversine(r.lat, r.lon, fix.lat, fix.lon) < radius);
    if (dup) {
      log(`${esc(item.name)} — same one as ${Math.round(haversine(dup.lat, dup.lon, fix.lat, fix.lon))} m back, not reported twice`);
      return;
    }
  }
  S.recent.push({ name: item.name, lat: fix.lat, lon: fix.lon, t: item.capturedAt });
  S.recent = S.recent.filter((r) => item.capturedAt - r.t < TRACK.cooldownS * 1000);
  const meta = {
    client_id: item.id, lat: fix.lat, lon: fix.lon, accuracy: fix.acc, captured_at: item.capturedAt,
    device: deviceInfo(), detections: item.dets,
  };
  await send({ id: item.id, meta, blob: await item.blob });
}

// ------------------------------------------------------------------------------------------ tracker
function boxIoU(a, b) {
  const w = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const h = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = w * h;
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter + 1e-9);
}

function track(dets, vw, vh) {
  const boxes = dets.map((d) => ({ x1: d.box[0] / vw, y1: d.box[1] / vh, x2: d.box[2] / vw, y2: d.box[3] / vh }));
  const pairs = [];
  S.tracks.forEach((t, ti) => boxes.forEach((b, di) => {
    if (t.name !== dets[di].name) return;
    const v = boxIoU(t.box, b);
    if (v >= TRACK.iou) pairs.push([v, ti, di]);
  }));
  pairs.sort((a, b) => b[0] - a[0]); // greedy: best overlaps first
  const tUsed = new Set(), dUsed = new Set();
  for (const [, ti, di] of pairs) {
    if (tUsed.has(ti) || dUsed.has(di)) continue;
    tUsed.add(ti); dUsed.add(di);
    const t = S.tracks[ti];
    t.box = boxes[di]; t.det = dets[di]; t.hits++; t.misses = 0;
  }
  S.tracks.forEach((t, ti) => { if (!tUsed.has(ti)) t.misses++; });
  dets.forEach((d, di) => {
    if (!dUsed.has(di)) S.tracks.push({ id: S.nextId++, name: d.name, box: boxes[di], det: d, hits: 1, misses: 0, sentRank: -1 });
  });

  for (const t of S.tracks) {
    if (t.misses) continue;
    const rank = RANK[t.det.severity];
    if (t.sentRank < 0 && t.hits >= TRACK.confirmHits) {
      t.sentRank = rank;
      submit(t, dets, false);
    } else if (t.sentRank >= 0 && rank > t.sentRank) {
      // Walking closer, the defect fills more of the frame. Severity is judged at the closest view, so a worse
      // rating is sent again; the server merges it into the same report and keeps the worse photo.
      t.sentRank = rank;
      submit(t, dets, true);
    }
  }
  S.tracks = S.tracks.filter((t) => t.misses <= TRACK.maxMisses);
}

// ------------------------------------------------------------------------------------------ detection
const raster = document.createElement("canvas");
const rctx = raster.getContext("2d", { willReadFrequently: true });

// ------------------------------------------------------------------------------------------ server mode
// Phones too slow for on-device inference stream frames to the server's fast model. Up to PIPELINE requests are in
// flight, so the frame rate follows server throughput instead of the network round trip; a result that arrives
// after a newer one is dropped. The masks trail the camera by about one round trip.
const PIPELINE = 3;
const SEND_SIDE = 480; // longest side of streamed frames (the fast server model runs at 416 px)
const pipe = { inflight: 0, seq: 0, shown: 0 };

async function predictOnServer(bitmap, vw, vh) {
  const scale = Math.min(1, SEND_SIDE / Math.max(vw, vh));
  const sw = Math.round(vw * scale), sh = Math.round(vh * scale);
  const small = document.createElement("canvas");
  small.width = sw; small.height = sh;
  small.getContext("2d").drawImage(bitmap, 0, 0, sw, sh);
  const fd = new FormData();
  fd.append("file", await toJpeg(small, 0.7), "frame.jpg");
  fd.append("conf", $("conf").value);
  fd.append("crack_conf", $("confCrack").value);
  fd.append("fast", "true");
  const res = await fetch("/predict", { method: "POST", body: fd });
  if (!res.ok) throw new Error(`server ${res.status}`);
  const data = await res.json();
  const mw = Math.round(sw / 4), mh = Math.round(sh / 4); // same resolution as on-device masks
  raster.width = mw; raster.height = mh;
  const dets = data.detections.map((d) => {
    rctx.clearRect(0, 0, mw, mh);
    rctx.fillStyle = "#fff";
    rctx.beginPath();
    for (const poly of d.polygons) {
      poly.forEach(([x, y], i) => (i ? rctx.lineTo(x * mw, y * mh) : rctx.moveTo(x * mw, y * mh)));
      rctx.closePath();
    }
    rctx.fill();
    const px = rctx.getImageData(0, 0, mw, mh).data;
    const mask = new Uint8Array(mw * mh);
    for (let i = 0; i < mask.length; i++) mask[i] = px[i * 4 + 3] > 127 ? 1 : 0;
    return { name: d.class, score: d.confidence, box: d.box.map((v) => v / scale), mask, mw, mh, areaFrac: d.area_frac };
  });
  return { dets, model: data.model, inferMs: data.timing_ms.inference_ms };
}

async function serverLoop() {
  while (S.running && S.mode === "server") {
    if (pipe.inflight >= PIPELINE || video.readyState < 2 || !video.videoWidth) { await sleep(15); continue; }
    const vw = video.videoWidth, vh = video.videoHeight;
    const bitmap = await createImageBitmap(video);
    const seq = ++pipe.seq;
    pipe.inflight++;
    predictOnServer(bitmap, vw, vh)
      .then((r) => {
        if (seq <= pipe.shown || !S.running || S.mode !== "server") return; // stale
        pipe.shown = seq;
        S.serverModel = r.model.replace(/\.onnx$/, "");
        S.inferMs.push(r.inferMs);
        show(r.dets, bitmap, vw, vh);
      })
      .catch(async (e) => { log(`Server error: ${esc(e.message)}`); await sleep(1000); })
      .finally(() => { pipe.inflight--; bitmap.close(); });
    await sleep(60); // stagger requests so they don't all come back together
  }
}

function draw(dets, vw, vh) {
  const dpr = window.devicePixelRatio || 1;
  const W = overlay.clientWidth, H = overlay.clientHeight;
  if (overlay.width !== Math.round(W * dpr) || overlay.height !== Math.round(H * dpr)) {
    overlay.width = Math.round(W * dpr);
    overlay.height = Math.round(H * dpr);
  }
  const ctx = overlay.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const s = Math.max(W / vw, H / vh); // same mapping as the video's object-fit: cover
  const dw = vw * s, dh = vh * s, dx = (W - dw) / 2, dy = (H - dh) / 2;
  if (paintMasks(dets, maskCanvas, COLORS)) {
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(maskCanvas, dx, dy, dw, dh);
  }
  ctx.font = "600 14px system-ui, sans-serif";
  ctx.textBaseline = "top";
  for (const d of dets) {
    const x = dx + d.box[0] * s, y = dy + d.box[1] * s;
    const color = COLORS[d.name] || "#b450ff";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(x, y, (d.box[2] - d.box[0]) * s, (d.box[3] - d.box[1]) * s);
    ctx.setLineDash([]);
    const text = `${d.name} ${Math.round(d.score * 100)}% · ${d.severity}`;
    const tw = ctx.measureText(text).width + 10;
    const ly = Math.max(0, y - 22), lx = Math.min(Math.max(0, x), W - tw);
    ctx.fillStyle = color;
    ctx.fillRect(lx, ly, tw, 20);
    ctx.fillStyle = "#111";
    ctx.fillText(text, lx + 5, ly + 3);
  }
}

function hud() {
  const el = $("fps");
  const engine = S.mode === "phone" && S.model ? `${S.model.backend.toUpperCase()} ${S.modelInfo.name}` : `SERVER ${S.serverModel || ""}`;
  el.textContent = `${S.fps.toFixed(1)} FPS · ${engine}`;
  el.className = "pill " + (S.fps >= MIN_FPS ? "ok" : "bad");
  if (S.frames % 15 === 0) {
    const secs = (performance.now() - S.started) / 1000;
    const med = [...S.inferMs].sort((a, b) => a - b)[Math.floor(S.inferMs.length / 2)];
    $("stats").innerHTML = `Frames ${S.frames} · mean ${(S.frames / secs).toFixed(1)} FPS since start` +
      (med ? ` · median ${S.mode === "phone" ? "on-phone" : "server"} inference ${med.toFixed(0)} ms` : "") +
      ` · camera ${video.videoWidth}×${video.videoHeight}` +
      (S.mode === "phone" ? ` · WASM threads ${ort.env.wasm.numThreads}` : "");
  }
}

// Everything after detection is shared by both modes. ``source`` is the frame the detections belong to.
function show(dets, source, vw, vh) {
  if (source !== frame) { // the report photo must be this frame, not the newer one on screen
    if (frame.width !== vw || frame.height !== vh) { frame.width = vw; frame.height = vh; }
    fctx.drawImage(source, 0, 0, vw, vh);
  }
  if (S.inferMs.length > 300) S.inferMs.shift();
  setSeverities(dets);
  draw(dets, vw, vh);
  if ($("autoReport").checked) track(dets, vw, vh);
  const now = performance.now();
  if (S.lastShow) {
    const fps = 1000 / Math.max(1, now - S.lastShow); // masks shown per second
    S.fps = S.fps ? S.fps * 0.85 + fps * 0.15 : fps;
  }
  S.lastShow = now;
  S.frames++;
  S.modelFrames++;
  hud();
}

async function phoneLoop() {
  while (S.running && S.mode === "phone") {
    if (video.readyState < 2 || !video.videoWidth) { await sleep(50); continue; }
    const vw = video.videoWidth, vh = video.videoHeight;
    if (frame.width !== vw || frame.height !== vh) { frame.width = vw; frame.height = vh; }
    fctx.drawImage(video, 0, 0, vw, vh);
    let r;
    try {
      r = await S.model.detect(frame, vw, vh);
    } catch (e) {
      console.error(e);
      log(`Detection error: ${esc(e.message)}`);
      await sleep(800);
      continue;
    }
    if (!S.running || S.mode !== "phone") break;
    S.inferMs.push(r.timing.infer);
    show(r.dets, frame, vw, vh);
    await autoTune();
    await new Promise(requestAnimationFrame); // let the browser paint the overlay
  }
}

async function loop() {
  while (S.running) {
    S.lastShow = 0;
    S.fps = 0;
    if (S.mode === "phone" && S.model) await phoneLoop();
    else await serverLoop();
  }
}

// If this phone cannot reach 5 FPS with the current input size, step down to the next smaller model.
async function autoTune() {
  if (S.mode !== "phone" || S.modelFrames !== 40) return;
  const mean = S.modelFrames / ((performance.now() - S.modelStart) / 1000);
  const cheaper = S.models.filter((m) => m.cost < S.modelInfo.cost).pop(); // models are sorted cheapest first
  if (mean < MIN_FPS && cheaper) {
    log(`${mean.toFixed(1)} FPS with ${esc(S.modelInfo.name)} — switching to ${esc(cheaper.name)} to stay above ${MIN_FPS} FPS`);
    await loadPhoneModel(cheaper);
  } else if (mean < MIN_FPS) {
    log(`This phone runs the smallest model at ${mean.toFixed(1)} FPS. For more, ⚙ → run the model on the server.`);
  }
}

// ------------------------------------------------------------------------------------------ start / stop
async function loadPhoneModel(m) {
  status(`Downloading model ${m.name} (${m.size_mb} MB)…`);
  $("go").disabled = true;
  try {
    const previous = S.model;
    S.model = await YoloSeg.create(m.url, { imgsz: m.imgsz, names: S.cfg.classes, conf: thresholds() });
    previous?.release();
    S.modelInfo = m;
    S.mode = "phone";
    $("modelSel").value = m.url;
    localStorage.setItem("roadwatch.model", m.name); // remember what works on this phone
    status(`Ready · ${S.model.backend.toUpperCase()} · ${m.name}${self.crossOriginIsolated ? "" : " · single-thread"}`);
  } catch (e) {
    console.error(e);
    S.mode = "server";
    $("runOn").value = "server";
    status(`This phone could not run the model (${e.message}); frames will be sent to the server instead.`);
  }
  S.modelFrames = 0;
  S.modelStart = performance.now();
  $("go").disabled = false;
  $("toggle").disabled = false;
}

function startGps() {
  if (!navigator.geolocation) { $("gps").textContent = "no GPS"; $("gps").className = "pill bad"; return; }
  S.watchId = navigator.geolocation.watchPosition(
    (p) => {
      setFix(p);
      const waiting = S.waitingForFix.splice(0);
      for (const it of waiting) {
        if (Date.now() - it.capturedAt < 30000) dispatch(it, S.fix);
        else log(`${esc(it.name)} dropped: no GPS fix within 30 s`);
      }
    },
    (e) => { $("gps").textContent = "GPS: " + e.message; $("gps").className = "pill bad"; },
    { enableHighAccuracy: true, maximumAge: 1000, timeout: 20000 },
  );
}

async function keepAwake() {
  try { if (S.running && navigator.wakeLock) S.wakeLock = await navigator.wakeLock.request("screen"); } catch {}
}
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") keepAwake(); });

async function start() {
  $("intro").classList.remove("show");
  try {
    S.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
  } catch (e) {
    $("intro").classList.add("show");
    status(`Camera not available: ${e.message}. The page must be opened over HTTPS and camera access allowed.`);
    return;
  }
  video.srcObject = S.stream;
  await video.play();
  startGps();
  S.running = true;
  S.started = performance.now();
  S.frames = 0;
  S.modelFrames = 0;
  S.modelStart = performance.now();
  keepAwake();
  $("toggle").textContent = "Stop";
  $("toggle").classList.add("stop");
  loop();
}

function stop() {
  S.running = false;
  S.stream?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  if (S.watchId != null) navigator.geolocation.clearWatch(S.watchId);
  S.wakeLock?.release?.();
  S.tracks = [];
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
  $("toggle").textContent = "Start";
  $("toggle").classList.remove("stop");
}

$("go").addEventListener("click", start);
$("toggle").addEventListener("click", () => (S.running ? stop() : start()));
$("settingsBtn").addEventListener("click", () => $("settings").classList.add("show"));
$("closeSettings").addEventListener("click", () => $("settings").classList.remove("show"));
for (const id of ["conf", "confCrack"]) {
  $(id).addEventListener("input", () => {
    $(id + "Val").textContent = Number($(id).value).toFixed(2);
    if (S.model) S.model.conf = thresholds();
  });
}
$("modelSel").addEventListener("change", () => {
  const m = S.models.find((x) => x.url === $("modelSel").value);
  if (m) loadPhoneModel(m);
});
$("runOn").addEventListener("change", async () => {
  if ($("runOn").value === "server") { S.mode = "server"; return; }
  if (S.model) S.mode = "phone";
  else if (S.models.length) await loadPhoneModel(S.models[0]);
});

async function init() {
  await Q.open().catch(() => null);
  updateNet();
  flush();
  try {
    S.cfg = await (await fetch("/api/config")).json();
  } catch {
    status("Server unreachable.");
    return;
  }
  const t = S.cfg.model?.conf_thresholds || {};
  $("conf").value = t.pothole ?? S.cfg.model?.conf_threshold ?? 0.35;
  $("confCrack").value = t.crack ?? 0.25;
  for (const id of ["conf", "confCrack"]) $(id + "Val").textContent = Number($(id).value).toFixed(2);
  S.models = (S.cfg.phone_models || []).filter((m) => m.imgsz).sort((a, b) => a.cost - b.cost);
  $("modelSel").innerHTML = S.models.map((m) => `<option value="${esc(m.url)}">${esc(m.variant)} · ${m.imgsz} px · ${m.size_mb} MB</option>`).join("");
  if (!S.models.length) {
    S.mode = "server";
    $("runOn").value = "server";
    status(S.cfg.model ? "No phone model on the server; frames will be sent to the server." : "No model on the server yet.");
    $("go").disabled = !S.cfg.model;
    $("toggle").disabled = !S.cfg.model;
    return;
  }
  // Start with the model this phone used last time (see /bench), otherwise a guess by backend: with WebGPU about
  // YOLOv8n at 640 px, on CPU about YOLOv8n at 416 px. autoTune() steps down if the phone stays under 5 FPS.
  const saved = S.models.find((m) => m.name === localStorage.getItem("roadwatch.model"));
  const budget = navigator.gpu ? 14 : 6; // relative cost units, see model_files() in app/config.py
  const first = saved || S.models.filter((m) => m.cost <= budget).pop() || S.models[0];
  await loadPhoneModel(first);
}

init().then(() => {
  if (new URLSearchParams(location.search).has("autostart")) start(); // e.g. a phone fixed in a holder
});
