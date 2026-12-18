// Admin page: every report with its photo; wrong detections can be taken off the map and put back.
"use strict";

const ADMIN_KEY = "roadwatch.admin"; // same key as the map page, which then shows a remove button in popups
const $ = (id) => document.getElementById(id);
let all = [];
let show = "all";

function token() { return localStorage.getItem(ADMIN_KEY) || ""; }

async function api(path, method = "GET") {
  const res = await fetch(path, { method, headers: { "x-admin-token": token() } });
  if (res.status === 403) {
    localStorage.removeItem(ADMIN_KEY);
    showLogin("That admin token was not accepted.");
    throw new Error("forbidden");
  }
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

function showLogin(msg = "") {
  $("panel").hidden = true;
  $("login").hidden = false;
  $("loginMsg").textContent = msg;
  $("token").focus();
}

async function load() {
  try {
    all = (await api("/api/admin/reports")).reports.sort((a, b) => b.id - a.id);
  } catch (e) {
    if (e.message !== "forbidden") toast("Could not load the reports: " + esc(e.message));
    return;
  }
  $("login").hidden = true;
  $("panel").hidden = false;
  render();
}

function card(r) {
  const osm = `https://www.openstreetmap.org/?mlat=${r.lat}&mlon=${r.lon}#map=19/${r.lat}/${r.lon}`;
  return `
    <li class="${r.removed ? "removed" : ""}" data-id="${r.id}">
      <img src="${esc(r.photo_url)}" alt="${esc(r.type)} photo with mask" loading="lazy">
      <div class="body">
        <div class="t">#${r.id} <span style="text-transform:capitalize">${esc(r.type)}</span> ${badge(r.severity)}
          ${r.removed ? '<span class="tag">removed</span>' : ""}</div>
        <div class="m">${(r.confidence * 100).toFixed(0)}% confidence · seen ${r.sightings}× · ${esc(r.source || "")}</div>
        <div class="m">${fmtTime(r.captured_at)}</div>
        <div class="m"><a href="${osm}" target="_blank" rel="noopener">${r.lat.toFixed(5)}, ${r.lon.toFixed(5)}</a>${r.accuracy_m != null ? ` ±${r.accuracy_m} m` : ""}</div>
        ${r.removed
          ? `<button class="btn ghost act" data-act="restore">Put back on the map</button>`
          : `<button class="btn ghost danger act" data-act="remove">Remove from map</button>`}
      </div>
    </li>`;
}

function render() {
  const onMap = all.filter((r) => !r.removed).length;
  $("cAll").textContent = all.length;
  $("cMap").textContent = onMap;
  $("cRemoved").textContent = all.length - onMap;
  const list = all.filter((r) => show === "all" || (show === "removed") === r.removed);
  $("grid").innerHTML = list.length ? list.map(card).join("") : `<li class="empty">Nothing here.</li>`;
}

$("loginForm").addEventListener("submit", (e) => {
  e.preventDefault();
  localStorage.setItem(ADMIN_KEY, $("token").value.trim());
  $("token").value = "";
  load();
});

$("logout").addEventListener("click", () => {
  localStorage.removeItem(ADMIN_KEY);
  all = [];
  $("grid").innerHTML = "";
  showLogin();
});

$("reload").addEventListener("click", load);

$("show").addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (!chip) return;
  show = chip.dataset.v;
  for (const c of $("show").children) c.classList.toggle("on", c === chip);
  render();
});

const lightbox = $("lightbox");
lightbox.addEventListener("click", () => lightbox.classList.remove("show"));

$("grid").addEventListener("click", async (e) => {
  const li = e.target.closest("li[data-id]");
  if (!li) return;
  const id = Number(li.dataset.id);
  if (e.target.tagName === "IMG") {
    lightbox.querySelector("img").src = e.target.src;
    lightbox.classList.add("show");
    return;
  }
  const btn = e.target.closest(".act");
  if (!btn) return;
  btn.disabled = true;
  try {
    if (btn.dataset.act === "remove") {
      await api(`/api/reports/${id}`, "DELETE");
      toast(`#${id} removed from the map`);
    } else {
      await api(`/api/reports/${id}/restore`, "POST");
      toast(`#${id} is back on the map`);
    }
    const r = all.find((x) => x.id === id);
    if (r) r.removed = btn.dataset.act === "remove";
    render();
  } catch (err) {
    btn.disabled = false;
    if (err.message !== "forbidden") toast("Did not work: " + esc(err.message));
  }
});

if (token()) load();
else showLogin();
