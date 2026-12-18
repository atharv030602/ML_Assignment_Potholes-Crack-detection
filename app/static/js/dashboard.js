// Live map dashboard: loads all reports, then receives new/merged ones over Server-Sent Events (no page refresh).
"use strict";

const reports = new Map(); // id -> report
const markers = new Map(); // id -> L.Marker
const filters = { type: new Set(["pothole", "crack"]), sev: new Set(["minor", "moderate", "severe"]) };
let follow = true;
let lastUpdate = 0; // newest updated_at seen, used to catch up after a reconnect

const map = L.map("map", { zoomControl: true, preferCanvas: true }).setView([20.59, 78.96], 5);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
}).addTo(map);
const layer = L.layerGroup().addTo(map);

// ------------------------------------------------------------------------------------------ markers and popups
function icon(r, isNew) {
  return L.divIcon({
    className: "",
    html: `<div class="pin ${esc(r.type)} ${esc(r.severity)}${isNew ? " new" : ""}"><b>${r.type === "pothole" ? "P" : "C"}</b></div>`,
    iconSize: [22, 22],
    iconAnchor: [11, 11],
    popupAnchor: [0, -12],
  });
}

function popupHtml(r) {
  const delivered = r.created_at - r.captured_at;
  return `<div class="pop">
    <img src="${esc(r.photo_url)}" alt="${esc(r.type)} photo with mask" loading="lazy" data-full="${esc(r.photo_url)}">
    <h3>${esc(r.type)} ${badge(r.severity)}</h3>
    <table>
      <tr><td>Type</td><td style="text-transform:capitalize">${esc(r.type)}</td></tr>
      <tr><td>Severity</td><td>${esc(r.severity)} <span style="color:var(--muted)">(${r.type === "crack" ? "all cracks" : "mask"} ${(r.area_frac * 100).toFixed(1)}% of frame)</span></td></tr>
      <tr><td>Confidence</td><td>${(r.confidence * 100).toFixed(0)}%</td></tr>
      <tr><td>Time</td><td>${fmtTime(r.captured_at)}</td></tr>
      <tr><td>Latitude</td><td class="mono">${r.lat.toFixed(6)}</td></tr>
      <tr><td>Longitude</td><td class="mono">${r.lon.toFixed(6)}</td></tr>
      <tr><td>GPS accuracy</td><td>${r.accuracy_m != null ? "±" + r.accuracy_m + " m" : "—"}</td></tr>
      <tr><td>Seen</td><td>${r.sightings}× <span style="color:var(--muted)">(merged into one report)</span></td></tr>
      <tr><td>Report #</td><td>${r.id} · ${esc(r.source || "")}${delivered >= 0 && delivered < 3600 ? ` · server got it ${delivered.toFixed(1)} s after capture` : ""}</td></tr>
    </table>
    ${localStorage.getItem(ADMIN_KEY) ? `<button class="btn ghost danger pop-remove" data-id="${r.id}">Wrong detection — remove from map</button>` : ""}
    </div>`;
}

function visible(r) {
  return filters.type.has(r.type) && filters.sev.has(r.severity);
}

// Saved by the admin page on this device only; shows a "Remove from map" button in popups.
const ADMIN_KEY = "roadwatch.admin";

function drop(id) {
  const m = markers.get(id);
  if (m) { m.closePopup(); layer.removeLayer(m); }
  markers.delete(id);
  reports.delete(id);
}

function upsert(r, isNew = false) {
  if (r.removed) { // removed by the admin while this page was disconnected
    lastUpdate = Math.max(lastUpdate, r.updated_at);
    drop(r.id);
    return;
  }
  reports.set(r.id, r);
  lastUpdate = Math.max(lastUpdate, r.updated_at);
  let m = markers.get(r.id);
  if (!m) {
    m = L.marker([r.lat, r.lon], { icon: icon(r, isNew), riseOnHover: true });
    m.bindPopup(() => popupHtml(reports.get(r.id)), { maxWidth: 300 });
    markers.set(r.id, m);
  } else {
    m.setLatLng([r.lat, r.lon]);
    m.setIcon(icon(r, isNew));
    if (m.isPopupOpen()) m.setPopupContent(popupHtml(r));
  }
  if (visible(r)) layer.addLayer(m);
  else layer.removeLayer(m);
}

function applyFilters() {
  for (const [id, r] of reports) {
    const m = markers.get(id);
    if (visible(r)) layer.addLayer(m);
    else layer.removeLayer(m);
  }
  renderFeed();
}

// ------------------------------------------------------------------------------------------ side panel
function renderStats() {
  const all = [...reports.values()];
  const count = (f) => all.filter(f).length;
  const sev = { minor: count((r) => r.severity === "minor"), moderate: count((r) => r.severity === "moderate"), severe: count((r) => r.severity === "severe") };
  document.getElementById("nTotal").textContent = all.length;
  document.getElementById("nPothole").textContent = count((r) => r.type === "pothole");
  document.getElementById("nCrack").textContent = count((r) => r.type === "crack");
  for (const k of ["minor", "moderate", "severe"]) {
    const cap = k[0].toUpperCase() + k.slice(1);
    document.getElementById("n" + cap).textContent = sev[k];
    document.getElementById("bar" + cap).style.width = all.length ? (100 * sev[k]) / all.length + "%" : "0";
  }
}

function renderFeed(flashId = null) {
  const list = [...reports.values()].filter(visible).sort((a, b) => b.updated_at - a.updated_at).slice(0, 150);
  const feed = document.getElementById("feed");
  if (!list.length) {
    feed.innerHTML = `<li class="empty" style="display:block">No reports yet. Open <a href="/live">Live camera</a> on a phone, or <a href="/upload">upload a photo</a>.</li>`;
    return;
  }
  feed.innerHTML = list.map((r) => `
    <li data-id="${r.id}" class="${r.id === flashId ? "flash" : ""}">
      <img src="${esc(r.photo_url)}" alt="" loading="lazy">
      <div>
        <div class="t">${esc(r.type)} ${badge(r.severity)}</div>
        <div class="m">${timeAgo(r.captured_at)} · ${(r.confidence * 100).toFixed(0)}% · seen ${r.sightings}×</div>
        <div class="m">${r.lat.toFixed(5)}, ${r.lon.toFixed(5)}</div>
      </div>
    </li>`).join("");
}

document.getElementById("feed").addEventListener("click", (e) => {
  const li = e.target.closest("li[data-id]");
  if (!li) return;
  const m = markers.get(Number(li.dataset.id));
  if (!m) return;
  map.flyTo(m.getLatLng(), Math.max(map.getZoom(), 18), { duration: 0.6 });
  setTimeout(() => m.openPopup(), 650);
  if (window.matchMedia("(max-width: 820px)").matches) document.getElementById("side").classList.add("collapsed");
});

document.getElementById("filters").addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (!chip) return;
  e.stopPropagation();
  chip.classList.toggle("on");
  if (chip.id === "follow") { follow = chip.classList.contains("on"); return; }
  const set = filters[chip.dataset.f];
  chip.classList.contains("on") ? set.add(chip.dataset.v) : set.delete(chip.dataset.v);
  applyFilters();
});

document.getElementById("sideHead").addEventListener("click", () => {
  if (window.matchMedia("(max-width: 820px)").matches) document.getElementById("side").classList.toggle("collapsed");
});

// Photo lightbox
const lightbox = document.getElementById("lightbox");
document.addEventListener("click", (e) => {
  const img = e.target.closest(".pop img");
  if (img) { lightbox.querySelector("img").src = img.dataset.full; lightbox.classList.add("show"); }
});
lightbox.addEventListener("click", () => lightbox.classList.remove("show"));

// Admin only: "Remove from map" in a popup (the token is checked by the server).
document.getElementById("map").addEventListener("click", async (e) => {
  const btn = e.target.closest(".pop-remove");
  if (!btn) return;
  const id = Number(btn.dataset.id);
  if (!confirm(`Remove report #${id} from the map? It is kept on the admin page and can be put back there.`)) return;
  btn.disabled = true;
  const res = await fetch(`/api/reports/${id}`, { method: "DELETE", headers: { "x-admin-token": localStorage.getItem(ADMIN_KEY) || "" } })
    .catch(() => null);
  if (res?.ok) { drop(id); renderStats(); renderFeed(); toast(`Report #${id} removed from the map`); return; }
  btn.disabled = false;
  if (res?.status === 403) { localStorage.removeItem(ADMIN_KEY); toast("Admin token not accepted — enter it again on /admin"); }
  else toast("Could not remove the report, try again");
});

// ------------------------------------------------------------------------------------------ data
async function load(since = null) {
  const url = since ? `/api/reports?since=${since}` : "/api/reports";
  const res = await fetch(url);
  if (!res.ok) throw new Error(res.statusText);
  const data = await res.json();
  data.reports.forEach((r) => upsert(r));
  renderStats();
  renderFeed();
  return data.reports;
}

function setConn(state, text) {
  const el = document.getElementById("conn");
  el.className = "status-dot " + state;
  el.textContent = text;
}

function connect() {
  const es = new EventSource("/api/stream");
  es.addEventListener("hello", () => {
    setConn("live", "live");
    if (lastUpdate) load(lastUpdate).catch(() => {}); // anything that happened while disconnected
  });
  es.addEventListener("report", (e) => {
    const { status, report: r } = JSON.parse(e.data);
    const isNew = status === "created";
    upsert(r, isNew);
    renderStats();
    renderFeed(r.id);
    const age = Date.now() / 1000 - r.captured_at;
    const ageText = age >= 0 && age < 3600 ? ` · on map ${age.toFixed(1)} s after capture` : "";
    toast(status === "restored" ? `${esc(r.type)} #${r.id} put back on the map`
      : isNew ? `New <b>${esc(r.type)}</b> ${badge(r.severity)}${ageText}`
      : `${esc(r.type)} #${r.id} seen again (${r.sightings}×) — merged, no duplicate pin`);
    if (follow && isNew) map.flyTo([r.lat, r.lon], Math.max(map.getZoom(), 17), { duration: 0.8 });
  });
  es.addEventListener("removed", (e) => {
    const { id } = JSON.parse(e.data);
    if (!reports.has(id)) return;
    drop(id);
    renderStats();
    renderFeed();
    toast(`Report #${id} removed from the map`);
  });
  es.addEventListener("reset", () => {
    layer.clearLayers(); reports.clear(); markers.clear(); lastUpdate = 0;
    renderStats(); renderFeed();
  });
  es.onerror = () => setConn("down", "reconnecting…"); // EventSource retries by itself
}

load()
  .then((list) => {
    if (list.length) map.fitBounds(L.latLngBounds(list.map((r) => [r.lat, r.lon])).pad(0.2), { maxZoom: 18 });
    else if (navigator.geolocation) // centre on the viewer when the map is empty
      navigator.geolocation.getCurrentPosition((p) => map.setView([p.coords.latitude, p.coords.longitude], 16), () => {}, { timeout: 5000 });
  })
  .catch(() => setConn("down", "server unreachable"))
  .finally(connect);

setInterval(() => renderFeed(), 30000); // refresh "x min ago"
