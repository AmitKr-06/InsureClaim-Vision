// frontend/app.js
const API = window.ICV.API_BASE;

async function api(path, { method = "GET", body, headers = {}, isForm = false } = {}) {
  const h = { "X-Actor-Id": window.ICV.actor, ...headers };
  if (!isForm && body && !(body instanceof FormData)) {
    h["Content-Type"] = "application/json";
    body = JSON.stringify(body);
  }
  const res = await fetch(API + path, { method, headers: h, body });
  const text = await res.text();
  let data; try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!res.ok) {
    const err = new Error((data && (data.detail?.message || data.detail || data.message)) || `HTTP ${res.status}`);
    err.status = res.status; err.data = data;
    throw err;
  }
  return data;
}

const $ = (sel) => document.querySelector(sel);

function setBadge(el, text, cls = "") {
  el.className = "badge " + cls;
  el.textContent = text;
}

function fmtDate(iso) {
  if (!iso) return "—";
  try { return new Date(iso).toLocaleString(); } catch { return iso; }
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderHeader(active) {
  const nav = document.getElementById("nav");
  if (!nav) return;
  nav.innerHTML = `
    <a href="/ui/" style="${active === 'home' ? 'text-decoration:underline' : ''}">Dashboard</a>
    <a href="/docs" target="_blank">API Docs</a>
    <a href="#" id="actorBtn">👤 ${esc(window.ICV.actor)}</a>
  `;
  document.getElementById("actorBtn").onclick = (e) => {
    e.preventDefault();
    const v = prompt("Your adjuster ID (X-Actor-Id):", window.ICV.actor);
    if (v && v.trim()) { window.ICV.setActor(v.trim()); location.reload(); }
  };
}