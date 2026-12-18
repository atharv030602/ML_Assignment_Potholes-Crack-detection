// Upload page: send a photo to /predict and draw the returned masks on a canvas.
"use strict";

const $ = (id) => document.getElementById(id);
let file = null;
let image = null; // decoded <img> of the chosen file

function msg(text, cls = "") {
  $("msg").className = "msg " + cls;
  $("msg").innerHTML = text;
}

function setFile(f) {
  if (!f || !f.type.startsWith("image/")) return msg("Please choose an image file.", "err");
  file = f;
  const url = URL.createObjectURL(f);
  image = new Image();
  image.onload = () => { show(null); run(); };
  image.src = url;
  $("run").disabled = false;
}

function show(result) {
  const maxSide = 1600; // canvas size, independent of the photo's resolution
  const s = Math.min(1, maxSide / Math.max(image.naturalWidth, image.naturalHeight));
  const w = Math.round(image.naturalWidth * s), h = Math.round(image.naturalHeight * s);
  const canvas = document.createElement("canvas");
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(image, 0, 0, w, h);
  if (result) drawDetections(ctx, result.detections, w, h);
  $("wrap").replaceChildren(canvas);
}

function renderRows(dets) {
  $("rows").innerHTML = dets.length
    ? dets.map((d) => `<tr>
        <td><span class="swatch" style="background:${COLORS[d.class]}"></span>${esc(d.class)}</td>
        <td>${(d.confidence * 100).toFixed(1)}%</td>
        <td>${badge(d.severity)}</td>
        <td>${(d.area_frac * 100).toFixed(2)}%</td></tr>`).join("")
    : `<tr><td colspan="4" style="color:var(--muted)">No pothole or crack found.</td></tr>`;
}

async function run() {
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("conf", $("conf").value);
  fd.append("crack_conf", $("confCrack").value);
  if ($("report").checked) {
    fd.append("report", "true");
    if ($("lat").value && $("lon").value) { fd.append("lat", $("lat").value); fd.append("lon", $("lon").value); }
  }
  $("run").disabled = true;
  msg('<span class="spinner" style="display:inline-block;width:14px;height:14px;border-width:2px;vertical-align:-2px"></span> detecting…');
  try {
    const res = await fetch("/predict", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
    show(data);
    renderRows(data.detections);
    const crack = data.by_type?.crack;
    $("crackSum").innerHTML = crack && crack.count > 1
      ? `${crack.count} cracks together cover ${(crack.area_frac * 100).toFixed(2)}% of the photo → ${badge(crack.severity)}`
      : "";
    const t = data.timing_ms;
    $("timing").textContent = `${data.count} detection(s) · model ${data.model} · inference ${t.inference_ms} ms (+${(t.preprocess_ms + t.postprocess_ms).toFixed(0)} ms pre/post) on the server CPU`;
    let text = "";
    if (data.location) text += `Location: ${data.location.lat.toFixed(6)}, ${data.location.lon.toFixed(6)} (${esc(data.location.source)}). `;
    if (data.reports) {
      text += data.reports.length
        ? data.reports.map((r) => r.status === "created"
            ? `Added <b>${esc(r.report.type)}</b> #${r.report.id} to the <a href="/">map</a>.`
            : `Same ${esc(r.report.type)} as report #${r.report.id} (${r.distance_m} m away), merged — no duplicate pin.`).join(" ")
        : "Nothing to report.";
    }
    msg(text, "ok");
  } catch (err) {
    msg("Error: " + esc(err.message), "err");
  } finally {
    $("run").disabled = false;
  }
}

$("file").addEventListener("change", (e) => setFile(e.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

for (const id of ["conf", "confCrack"]) {
  $(id).addEventListener("input", () => ($(id + "Val").textContent = Number($(id).value).toFixed(2)));
  $(id).addEventListener("change", run);
}
$("run").addEventListener("click", run);
$("report").addEventListener("change", () => ($("locBox").style.display = $("report").checked ? "block" : "none"));
$("locate").addEventListener("click", () => {
  if (!navigator.geolocation) return msg("This browser has no geolocation.", "err");
  msg("Getting your location…");
  navigator.geolocation.getCurrentPosition(
    (p) => { $("lat").value = p.coords.latitude.toFixed(7); $("lon").value = p.coords.longitude.toFixed(7); msg(`Location set (±${Math.round(p.coords.accuracy)} m).`, "ok"); },
    (e) => msg("Location error: " + esc(e.message), "err"),
    { enableHighAccuracy: true, timeout: 10000 });
});

fetch("/api/config").then((r) => r.json()).then((c) => {
  if (c.model) {
    const t = c.model.conf_thresholds || {};
    $("conf").value = t.pothole ?? c.model.conf_threshold;
    $("confCrack").value = t.crack ?? 0.25;
    for (const id of ["conf", "confCrack"]) $(id + "Val").textContent = Number($(id).value).toFixed(2);
  } else msg("The model is not loaded on the server yet, so detection is unavailable.", "err");
}).catch(() => {});
