// Speed test: every exported model x every backend on this device; results are saved on the server (/api/bench).
"use strict";

const $ = (id) => document.getElementById(id);
const FRAMES = 15;
const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
let gpuName = null;

// A 1280x720 test frame with road-like texture (inference time does not depend on the content).
function testFrame() {
  const c = document.createElement("canvas");
  c.width = 1280; c.height = 720;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(1280, 720);
  for (let i = 0; i < img.data.length; i += 4) {
    const v = 70 + Math.random() * 60;
    img.data[i] = img.data[i + 1] = img.data[i + 2] = v;
    img.data[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

async function describeDevice() {
  if (navigator.gpu) {
    try {
      const a = await navigator.gpu.requestAdapter();
      const info = a?.info || {};
      gpuName = [info.vendor, info.architecture, info.description].filter(Boolean).join(" ") || "available";
    } catch { gpuName = "error"; }
  }
  $("device").textContent = `CPU threads: ${navigator.hardwareConcurrency || "?"} · WebGPU: ${gpuName || "not available"} · ` +
    `multi-threaded WASM: ${self.crossOriginIsolated ? "yes" : "no"}`;
}

function render(results) {
  $("rows").innerHTML = results.map((r) => `<tr data-name="${esc(r.model)}" style="cursor:pointer">
      <td>${esc(r.model)}</td><td>${esc(r.backend)}</td>
      <td>${r.error ? "—" : r.infer_ms.toFixed(0) + " ms"}</td>
      <td>${r.error ? `<span style="color:#ff7b7b">${esc(r.error)}</span>` : r.total_ms.toFixed(0) + " ms"}</td>
      <td>${r.error ? "" : `<b style="color:${r.fps >= 5 ? "var(--accent)" : "#ff7b7b"}">${r.fps.toFixed(1)}</b>`}</td></tr>`).join("");
}

async function run() {
  $("run").disabled = true;
  const cfg = await (await fetch("/api/config")).json();
  const models = (cfg.phone_models || []).filter((m) => m.imgsz);
  if (!models.length) { $("status").textContent = "No models on the server yet."; $("run").disabled = false; return; }
  const backends = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
  const frame = testFrame();
  const results = [];
  for (const backend of backends) {
    for (const m of models) {
      $("status").textContent = `Testing ${m.name} on ${backend}…`;
      const row = { model: m.name, backend, imgsz: m.imgsz };
      try {
        const yolo = await YoloSeg.create(m.url, { imgsz: m.imgsz, names: cfg.classes, backends: [backend] });
        const total = [], infer = [];
        for (let i = 0; i < FRAMES; i++) {
          const t0 = performance.now();
          const { timing } = await yolo.detect(frame, frame.width, frame.height);
          total.push(performance.now() - t0);
          infer.push(timing.infer);
        }
        await yolo.release();
        Object.assign(row, { infer_ms: median(infer), total_ms: median(total), fps: 1000 / median(total) });
      } catch (e) {
        row.error = String(e.message || e).slice(0, 120);
      }
      results.push(row);
      render(results);
    }
  }
  $("status").textContent = "Done — results saved on the server.";
  fetch("/api/bench", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_agent: navigator.userAgent, gpu: gpuName, threads: navigator.hardwareConcurrency || null, results }),
  }).catch(() => ($("status").textContent = "Done (could not save results on the server)."));
  $("run").disabled = false;
}

$("rows").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-name]");
  if (!tr) return;
  localStorage.setItem("roadwatch.model", tr.dataset.name);
  $("status").textContent = `The live page will start with ${tr.dataset.name}.`;
});
$("run").addEventListener("click", run);
describeDevice();
