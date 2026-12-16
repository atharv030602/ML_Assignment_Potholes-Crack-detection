// Small helpers shared by the dashboard, upload and live pages.
"use strict";

const COLORS = { pothole: "#ff5e24", crack: "#00c4ff" };
const SEV_COLORS = { minor: "#f2c230", moderate: "#ff8a2a", severe: "#e5383b" };

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function fmtTime(unixSeconds) {
  return new Date(unixSeconds * 1000).toLocaleString(undefined, {
    day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", second: "2-digit",
  });
}

function timeAgo(unixSeconds) {
  const s = Math.max(0, Date.now() / 1000 - unixSeconds);
  if (s < 60) return `${Math.round(s)} s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

let toastTimer = null;
function toast(html, ms = 3500) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.innerHTML = html;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), ms);
}

function badge(sev) {
  return `<span class="badge ${esc(sev)}">${esc(sev)}</span>`;
}

// Draw detections (normalised polygons) over an image on a canvas.
function drawDetections(ctx, dets, w, h, opts = {}) {
  const lw = Math.max(2, Math.round(Math.max(w, h) / 450));
  const font = Math.max(12, Math.round(Math.max(w, h) / 55));
  for (const d of dets) {
    const color = COLORS[d.class] || "#b450ff";
    ctx.beginPath();
    for (const poly of d.polygons) {
      poly.forEach(([x, y], i) => (i ? ctx.lineTo(x * w, y * h) : ctx.moveTo(x * w, y * h)));
      ctx.closePath();
    }
    ctx.globalAlpha = opts.fillAlpha ?? 0.42;
    ctx.fillStyle = color;
    ctx.fill("evenodd");
    ctx.globalAlpha = 1;
    ctx.lineWidth = lw;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  if (opts.labels === false) return;
  ctx.font = `600 ${font}px system-ui, sans-serif`;
  ctx.textBaseline = "top";
  for (const d of dets) {
    const color = COLORS[d.class] || "#b450ff";
    let x = Infinity, y = Infinity;
    for (const poly of d.polygons) for (const [px, py] of poly) { x = Math.min(x, px * w); y = Math.min(y, py * h); }
    const text = `${d.class} ${(d.confidence * 100).toFixed(0)}%${d.severity ? " · " + d.severity : ""}`;
    const tw = ctx.measureText(text).width + 10;
    const th = font + 8;
    x = Math.min(Math.max(0, x), w - tw);
    y = y - th > 0 ? y - th : y;
    ctx.fillStyle = color;
    ctx.fillRect(x, y, tw, th);
    ctx.fillStyle = "#111";
    ctx.fillText(text, x + 5, y + 4);
  }
}
