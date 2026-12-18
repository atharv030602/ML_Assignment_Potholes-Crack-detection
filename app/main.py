"""FastAPI app: /predict, report intake, live updates (SSE) and the web pages.

Run locally:  uvicorn app.main:app --reload    then open http://localhost:8000
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from .config import STATIC_DIR, load_settings, model_files
from .detector import SegModel, detection_from_mask_png, detection_from_polygons
from .events import EventBus
from .images import decode_image, draw_detections, encode_jpeg
from .persist import DataMirror
from .reports import ReportService, public_report
from .severity import Severity
from .store import Store

log = logging.getLogger("uvicorn.error")
SETTINGS = load_settings()
PHOTOS_DIR = SETTINGS.data_dir / "photos"
PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_CLASSES = {"pothole": 0, "crack": 1}


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = SETTINGS
    if s.cpu_threads > 0:
        cv2.setNumThreads(s.cpu_threads)
        log.info("ONNX Runtime and OpenCV limited to %d thread(s)", s.cpu_threads)
    app.state.model, app.state.fast_model, app.state.model_error = None, None, None
    if s.model_path and s.model_path.exists():
        try:
            app.state.model = SegModel(s.model_path, s.class_conf, s.iou, s.max_det, s.cpu_threads)
            log.info("model loaded: %s", app.state.model.info())
            app.state.fast_model = app.state.model
            if s.fast_model_path and s.fast_model_path.exists() and s.fast_model_path != s.model_path:
                app.state.fast_model = SegModel(s.fast_model_path, s.class_conf, s.iou, s.max_det, s.cpu_threads)
                log.info("fast model for streamed live frames: %s", s.fast_model_path.name)
        except Exception as e:  # keep the dashboard up even if the model file is broken
            app.state.model_error = f"failed to load {s.model_path}: {e}"
            log.error(app.state.model_error)
    else:
        app.state.model_error = "no ONNX model found: put e.g. y8s_640.onnx in app/static/models or set MODEL_PATH"
        log.warning(app.state.model_error)
    app.state.severity = Severity(s.thresholds_path)
    app.state.mirror = _restore_data(s.hf_data_repo, s.data_dir) if s.hf_data_repo else None
    app.state.store = Store(s.data_dir / "reports.sqlite3")
    app.state.reports = ReportService(app.state.store, app.state.severity, s, PHOTOS_DIR)
    if app.state.mirror:
        app.state.mirror.start(app.state.store.snapshot)
    app.state.bus = EventBus()
    app.state.started = time.time()
    yield
    if app.state.mirror:
        app.state.mirror.stop()
    app.state.store.close()


def _restore_data(repo_id: str, data_dir) -> DataMirror | None:
    """Load saved reports from the HF dataset repo. If that fails, run without it so the saved copy is not
    overwritten by an empty database."""
    for attempt in range(3):
        try:
            mirror = DataMirror(repo_id, data_dir)
            n = mirror.restore()
            log.info("reports restored from %s (%d photos)", repo_id, n)
            return mirror
        except Exception as e:
            log.error("could not restore reports from %s (try %d of 3): %s", repo_id, attempt + 1, e)
            time.sleep(3)
    log.error("reports will NOT be saved to %s in this run", repo_id)
    return None


app = FastAPI(
    title="Road damage detection API",
    description="YOLOv8-seg pothole and crack segmentation, GPS reports with duplicate merging, live map updates.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,  # /docs is our own page (static/docs.html): site header, quick start, Swagger UI in the dark theme
    openapi_tags=[
        {"name": "detection", "description": "Find potholes and cracks in a photo"},
        {"name": "reports", "description": "Defects on the map: one report per defect, later sightings merged in"},
        {"name": "info", "description": "Server status, phone page settings, phone speed tests"},
    ],
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/media", StaticFiles(directory=PHOTOS_DIR), name="media")


# --------------------------------------------------------------------------------------------- helpers
def _model(request: Request, fast: bool = False) -> SegModel:
    model = request.app.state.fast_model if fast else request.app.state.model
    if model is None:
        raise HTTPException(503, request.app.state.model_error or "model not loaded")
    return model


async def _read_image(file: UploadFile):
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    if len(data) > SETTINGS.max_upload_mb * 1e6:
        raise HTTPException(413, f"image larger than {SETTINGS.max_upload_mb} MB")
    try:
        return await run_in_threadpool(decode_image, data, SETTINGS.max_side)
    except Exception:
        raise HTTPException(400, "not a readable image (JPEG, PNG or WebP expected)")


def _saved(request: Request):
    """Tell the HF backup (if any) that reports, photos or bench results changed."""
    if request.app.state.mirror:
        request.app.state.mirror.changed()


def _require_admin(token: str | None):
    if not SETTINGS.admin_token or token != SETTINGS.admin_token:
        raise HTTPException(403, "admin token required")


def _publish(request: Request, results: list[dict]):
    if any(r["status"] != "duplicate" for r in results):
        _saved(request)
    for r in results:
        if r["status"] != "duplicate":
            request.app.state.bus.publish("report", r)
            rep = r["report"]
            log.info("report %s #%d %s %s (%.6f, %.6f) sightings=%d", r["status"], rep["id"], rep["type"],
                     rep["severity"], rep["lat"], rep["lon"], rep["sightings"])


def _page(name: str) -> FileResponse:
    path = STATIC_DIR / name
    if not path.exists():
        raise HTTPException(404, f"{name} not built yet")
    return FileResponse(path, headers={"Cache-Control": "no-cache"})


# --------------------------------------------------------------------------------------------- pages
@app.get("/", include_in_schema=False)
def dashboard_page():
    return _page("index.html")


@app.get("/upload", include_in_schema=False)
def upload_page():
    return _page("upload.html")


def _isolated_page(name: str) -> FileResponse:
    response = _page(name)
    # Cross-origin isolation unlocks SharedArrayBuffer, i.e. multi-threaded WebAssembly for on-phone inference.
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return response


@app.get("/docs", include_in_schema=False)
def docs_page():
    return _page("docs.html")


@app.get("/admin", include_in_schema=False)
def admin_page():
    return _page("admin.html")


@app.get("/live", include_in_schema=False)
def live_page():
    return _isolated_page("live.html")


@app.get("/bench", include_in_schema=False)
def bench_page():
    return _isolated_page("bench.html")


# --------------------------------------------------------------------------------------------- info
@app.get("/health", tags=["info"], summary="Server and model status")
def health(request: Request):
    model = request.app.state.model
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model": model.info() if model else request.app.state.model_error,
        "fast_model": request.app.state.fast_model.path.name if request.app.state.fast_model else None,
        "uptime_s": round(time.time() - request.app.state.started),
        "dashboards_connected": request.app.state.bus.subscribers,
        "backup": request.app.state.mirror.status() if request.app.state.mirror else None,
    }


@app.get("/api/config", tags=["info"], summary="Settings for the phone page")
def config(request: Request):
    """Everything the phone page needs: classes, severity thresholds, dedup rule and the ONNX models it can load."""
    model = request.app.state.model
    phone_models = [{"url": f"/static/models/{m['path'].name}", **{k: v for k, v in m.items() if k != "path"}}
                    for m in model_files()]  # cheapest first
    return {
        "classes": model.info()["classes"] if model else list(DEFAULT_CLASSES),
        "model": model.info() if model else None,
        "severity": request.app.state.severity.info(),
        "dedup": {
            "radius_m": SETTINGS.dedup_radius_m,
            "max_radius_m": SETTINGS.dedup_max_radius_m,
            "rule": "same type within max(radius, GPS accuracy) metres of an existing report -> merged into it",
        },
        "phone_models": phone_models,
        "privacy_blur": SETTINGS.blur,
    }


# --------------------------------------------------------------------------------------------- detection API
# A real response from the free server, shown on /docs (polygon shortened).
PREDICT_EXAMPLE = {
    "image": {"width": 204, "height": 148},
    "model": "y8n_640.onnx",
    "timing_ms": {"preprocess_ms": 5.4, "inference_ms": 1017.3, "postprocess_ms": 188.9},
    "conf_thresholds": {"pothole": 0.35, "crack": 0.25},
    "count": 1,
    "detections": [{
        "class_id": 0, "class": "pothole", "confidence": 0.8909, "severity": "severe", "area_frac": 0.3335,
        "box": [16.2, 23.6, 199.6, 103.5], "polygons": [[[0.0784, 0.4797], [0.0784, 0.5405], [0.1029, 0.5676]]],
    }],
    "by_type": {"pothole": {"count": 1, "area_frac": 0.3335, "severity": "severe"}},
    "location": {"lat": 21.1458, "lon": 79.0882, "accuracy_m": 10.0, "source": "request"},
}


# Examples fill the form when "Try it out" is pressed on /docs; without them Swagger UI fills in the minimum values
# (lat -90, lon -180, confidence 0.01).
@app.post("/predict", tags=["detection"], summary="Detect potholes and cracks in a photo",
          responses={200: {"content": {"application/json": {"example": PREDICT_EXAMPLE}}}})
async def predict(
    request: Request,
    file: UploadFile = File(..., description="photo (JPEG / PNG / WebP)"),
    lat: float | None = Form(None, ge=-90, le=90, examples=[21.1458],
                             description="latitude of the photo (optional; clear it to use the photo's EXIF GPS)"),
    lon: float | None = Form(None, ge=-180, le=180, examples=[79.0882], description="longitude of the photo (optional)"),
    accuracy: float | None = Form(None, ge=0, examples=[10], description="GPS accuracy in metres (optional)"),
    report: bool = Form(False, description="also put the detections on the map (needs lat/lon or EXIF GPS)"),
    annotate: bool = Form(False, description="add the photo with masks drawn as base64 JPEG"),
    conf: float | None = Form(None, ge=0.01, le=1, examples=[0.35],
                              description="confidence threshold for every class (empty: 0.35 for potholes, 0.25 for "
                                          "cracks)"),
    crack_conf: float | None = Form(None, ge=0.01, le=1, examples=[0.25],
                                    description="confidence threshold for cracks only (overrides conf for cracks)"),
    fast: bool = Form(False, description="use the small fast model (live frames streamed from a phone)"),
):
    """Detect potholes and cracks. Returns masks as polygons (normalised 0-1 x/y), confidence and severity.

    Severity: a pothole by its own mask; cracks by all cracks in the photo together (``by_type``)."""
    if (lat is None) != (lon is None):
        raise HTTPException(422, "give both lat and lon, or neither")
    model = _model(request, fast)
    bgr, (ow, oh), exif_gps = await _read_image(file)
    thresholds = model.thresholds(conf)
    if crack_conf is not None:
        thresholds["crack"] = crack_conf
    dets, timing = await run_in_threadpool(model.predict, bgr, thresholds)
    h, w = bgr.shape[:2]
    sx, sy = ow / w, oh / h
    severity = request.app.state.severity
    severities = severity.for_frame(dets)
    by_type = {
        cls: {"count": sum(d.name == cls for d in dets), "area_frac": round(area, 5),
              "severity": severity.classify(cls, area)}
        for cls, area in severity.class_areas(dets).items()
    }

    location = None
    if lat is not None:
        location = {"lat": lat, "lon": lon, "accuracy_m": accuracy, "source": "request"}
    elif exif_gps:
        location = {"lat": exif_gps[0], "lon": exif_gps[1], "accuracy_m": None, "source": "photo EXIF"}

    resp = {
        "image": {"width": ow, "height": oh},
        "model": model.path.name,
        "timing_ms": timing,
        "conf_thresholds": thresholds,
        "count": len(dets),
        "detections": [
            {
                "class_id": d.class_id,
                "class": d.name,
                "confidence": round(d.confidence, 4),
                "severity": sev,
                "area_frac": round(d.area_frac, 5),
                "box": [round(d.box[0] * sx, 1), round(d.box[1] * sy, 1), round(d.box[2] * sx, 1),
                        round(d.box[3] * sy, 1)],
                "polygons": [[[round(float(x) / w, 5), round(float(y) / h, 5)] for x, y in p] for p in d.polygons()],
            }
            for d, sev in zip(dets, severities)
        ],
        "by_type": by_type,
        "location": location,
    }
    if report:
        if location is None:
            raise HTTPException(422, "report=true needs lat/lon or a photo with GPS in its EXIF data")
        results = await run_in_threadpool(
            request.app.state.reports.submit, bgr, dets, location["lat"], location["lon"], accuracy, time.time(),
            None, "upload", request.headers.get("user-agent", "")[:120],
        )
        _publish(request, results)
        resp["reports"] = results
    if annotate:
        jpg = await run_in_threadpool(lambda: encode_jpeg(draw_detections(bgr, dets, severities)))
        resp["annotated_jpeg_base64"] = base64.b64encode(jpg).decode()
    return resp


# --------------------------------------------------------------------------------------------- reports API
class ClientDetection(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    cls: str = Field(alias="class", description="pothole | crack")
    confidence: float = Field(ge=0, le=1)
    polygons: list[list[list[float]]] = Field(default_factory=list, max_length=20,
                                              description="normalised [[x, y], ...]")
    mask_png: str | None = Field(None, max_length=300_000,
                                 description="base64 PNG mask covering the whole frame (any resolution)")


class ReportMeta(BaseModel):
    client_id: str | None = Field(None, max_length=64, description="unique id per frame; makes retries safe")
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    accuracy: float | None = Field(None, ge=0, description="GPS accuracy (m)")
    captured_at: float | None = Field(None, description="Unix time of the frame, seconds or milliseconds")
    device: str | None = Field(None, max_length=120)
    detections: list[ClientDetection] = Field(default_factory=list, max_length=50,
                                              description="on-device detections; empty -> the server runs the model")


@app.post("/api/reports", tags=["reports"], summary="Report a defect from the live page")
async def create_report(
    request: Request,
    photo: UploadFile = File(..., description="the camera frame (without overlay)"),
    meta: str = Form(..., description="ReportMeta as JSON"),
):
    """Report from the live phone page. The phone sends the frame, its detections and the GPS fix; the server
    computes severity, blurs faces/plates, draws the masks, merges duplicates and pushes the pin to dashboards."""
    try:
        m = ReportMeta.model_validate_json(meta)
    except ValidationError as e:
        raise HTTPException(422, json.loads(e.json(include_url=False)))
    bgr, _, _ = await _read_image(photo)
    h, w = bgr.shape[:2]
    model = request.app.state.model
    class_ids = {name: i for i, name in model.names.items()} if model else DEFAULT_CLASSES
    if m.detections:
        dets = []
        for cd in m.detections:
            if cd.cls not in class_ids:
                raise HTTPException(422, f"unknown class {cd.cls!r}; expected one of {list(class_ids)}")
            if cd.mask_png:
                try:
                    png = base64.b64decode(cd.mask_png, validate=True)
                    d = detection_from_mask_png(class_ids[cd.cls], cd.cls, cd.confidence, png, (h, w))
                except ValueError as e:  # binascii.Error is a ValueError too
                    raise HTTPException(422, f"bad mask_png: {e}")
            elif cd.polygons:
                d = detection_from_polygons(class_ids[cd.cls], cd.cls, cd.confidence, cd.polygons, (h, w))
            else:
                raise HTTPException(422, "each detection needs mask_png or polygons")
            if d is not None:
                dets.append(d)
    else:
        dets, _ = await run_in_threadpool(_model(request).predict, bgr)
    captured = m.captured_at / 1000 if m.captured_at and m.captured_at > 1e11 else m.captured_at
    results = await run_in_threadpool(
        request.app.state.reports.submit, bgr, dets, m.lat, m.lon, m.accuracy, captured, m.client_id, "live",
        m.device,
    )
    _publish(request, results)
    return {"server_time": time.time(), "results": results}


@app.get("/api/reports", tags=["reports"], summary="List all reports")
def list_reports(request: Request, since: float | None = Query(None, description="only reports updated after this "
                                                                                  "Unix time"),
                 limit: int = Query(1000, ge=1, le=5000)):
    # With ?since=, reports removed since then are included (flagged "removed") so open dashboards drop their pins.
    rows = request.app.state.store.list_reports(since, limit, include_removed=since is not None)
    return {"server_time": time.time(), "reports": [public_report(r) for r in rows]}


@app.get("/api/reports.geojson", tags=["reports"], summary="All reports as GeoJSON")
def reports_geojson(request: Request):
    """All reports as GeoJSON (open in QGIS / geojson.io for the road-test analysis)."""
    feats = []
    for r in request.app.state.store.list_reports(limit=100_000):
        p = public_report(r)
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [p["lon"], p["lat"]]},
                      "properties": {k: v for k, v in p.items() if k not in ("lat", "lon")}})
    return {"type": "FeatureCollection", "features": feats}


@app.get("/api/reports/{report_id}", tags=["reports"], summary="One report")
def get_report(request: Request, report_id: int):
    r = request.app.state.store.get_report(report_id)
    if not r or r["removed_at"] is not None:
        raise HTTPException(404, "report not found")
    return public_report(r)


@app.get("/api/stats", tags=["reports"], summary="Counts per type and severity")
def stats(request: Request):
    return request.app.state.store.stats()


@app.delete("/api/reports", tags=["reports"], summary="Delete all reports (admin token)")
def clear_reports(request: Request, x_admin_token: str | None = Header(None)):
    """Remove all reports (e.g. before the road test). Needs the ADMIN_TOKEN set on the server."""
    _require_admin(x_admin_token)
    n = request.app.state.reports.clear()
    _saved(request)
    request.app.state.bus.publish("reset", {"deleted": n})
    return {"deleted": n}


@app.delete("/api/reports/{report_id}", tags=["reports"], summary="Take a wrong report off the map (admin token)")
def remove_report(request: Request, report_id: int, x_admin_token: str | None = Header(None)):
    """For wrong detections. The report leaves the map, the stats and duplicate merging, but is kept: it can be put
    back with /restore and still counts as a false alert in the road test."""
    _require_admin(x_admin_token)
    if not request.app.state.store.set_removed(report_id, True):
        raise HTTPException(404, "report not found")
    _saved(request)
    request.app.state.bus.publish("removed", {"id": report_id})
    return {"removed": report_id}


@app.post("/api/reports/{report_id}/restore", tags=["reports"], summary="Put a removed report back (admin token)")
def restore_report(request: Request, report_id: int, x_admin_token: str | None = Header(None)):
    _require_admin(x_admin_token)
    if not request.app.state.store.set_removed(report_id, False):
        raise HTTPException(404, "report not found")
    _saved(request)
    rep = public_report(request.app.state.store.get_report(report_id))
    request.app.state.bus.publish("report", {"status": "restored", "report": rep})
    return rep


@app.get("/api/admin/reports", tags=["reports"], summary="All reports, also removed ones (admin token)")
def admin_reports(request: Request, x_admin_token: str | None = Header(None)):
    _require_admin(x_admin_token)
    rows = request.app.state.store.list_reports(limit=100_000, include_removed=True)
    out = []
    for r in rows:
        p = public_report(r)
        p["device"] = r.get("device")
        out.append(p)
    return {"server_time": time.time(), "reports": out}


class BenchResult(BaseModel):
    user_agent: str = Field(max_length=400)
    gpu: str | None = Field(None, max_length=200)
    threads: int | None = None
    results: list[dict] = Field(max_length=40)


@app.post("/api/bench", tags=["info"], summary="Save phone speed-test results")
def save_bench(b: BenchResult, request: Request):
    """On-phone speed test results from /bench, kept for the training report (FPS per model / size / backend)."""
    entry = {"time": time.time(), **b.model_dump()}
    with open(SETTINGS.data_dir / "bench.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    _saved(request)
    return {"saved": True}


@app.get("/api/bench", tags=["info"], summary="Phone speed-test results")
def list_bench():
    path = SETTINGS.data_dir / "bench.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line] if path.exists() else []
    return {"runs": rows}


@app.get("/api/stream", tags=["reports"], summary="Live updates (server-sent events)")
async def stream(request: Request):
    """Server-Sent Events: ``report`` events (created / merged) as they happen; ``reset`` after a clear."""
    bus: EventBus = request.app.state.bus
    q = bus.subscribe()

    async def events():
        try:
            yield f"retry: 2000\nevent: hello\ndata: {json.dumps({'server_time': time.time()})}\n\n"
            while True:
                try:
                    yield await asyncio.wait_for(q.get(), timeout=15)
                except asyncio.TimeoutError:
                    if await request.is_disconnected() or not bus.is_subscribed(q):
                        break
                    yield ": keep-alive\n\n"  # stops proxies from closing an idle connection
        finally:
            bus.unsubscribe(q)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})
