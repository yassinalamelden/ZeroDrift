// ZeroDrift web app. Plain JavaScript, no build step. Data comes from the FastAPI server in app/web/server.py.
// Text from the data is always set with textContent, never as HTML.
"use strict";

const COLORS = { clean: "#0e8a63", malware: "#2f6fd0", miss: "#c2412d", other: "#cfd5dd", star: "#f2a600" };
const FAMILY_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
const state = { split: "challenge", file: null, info: null, map: null, layer: "label", view: null, points: [] };

// ---------- small helpers ----------
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "style") node.setAttribute("style", v);
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined) node.append(c instanceof Node ? c : String(c));
  return node;
}
const $ = (id) => document.getElementById(id);
const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
// Probabilities: never show 0.0% or 100.0% for a score that is only close to it.
const prob = (x) => (x < 0.001 ? "<0.1%" : x > 0.999 ? ">99.9%" : pct(x));
async function api(path, options) {
  const r = await fetch(path, options);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail || `Request failed (${r.status})`);
  return body;
}
function toast(message) {
  const t = el("div", { class: "toast", role: "status" }, message);
  document.body.append(t);
  setTimeout(() => t.remove(), 4000);
}

// ---------- tabs ----------
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".panel").forEach((p) => { p.hidden = p.id !== `tab-${b.dataset.tab}`; });
  if (b.dataset.tab === "demo") drawMap();
}));

// ---------- start ----------
async function start() {
  const info = state.info = await api("/api/info");
  $("model-line").textContent = `Model ${info.run} on ${info.file_type} files. A file is flagged above ${pct(info.threshold)}, ` +
    `the level that gives 1% false alarms on the validation weeks. Click any example, or press M for a file the model misses.`;
  renderStories(info.stories);
  renderResults(info.results);
  if (info.error_analysis) {
    const e = info.error_analysis;
    $("challenge-line").textContent = `Malware that no antivirus product detected when it was first scanned. ZeroDrift catches ` +
      `${pct(e.detected_zerodrift)} of the ${info.file_type} challenge files and LightGBM ${pct(e.detected_lgbm)}; ` +
      `${pct(e.missed_by_both_lgbm)} are missed by both.`;
  }
  if (!info.has_lgbm) $("compare-card").querySelector(".card-title").textContent = "ZeroDrift on this file (no LightGBM scores saved)";
  if (info.has_map) { state.map = await api("/api/map"); resetView(); drawMap(); renderLegend(); }
  else $("map").parentElement.replaceChildren(el("p", { class: "muted", style: "padding:16px" }, "No map yet: run python -m eval.embeddings."));
  updateWhatif();
}

function renderStories(stories) {
  const box = $("stories");
  box.replaceChildren(...stories.map((s) => el("button", {
    class: "story", "data-split": s.split, "data-row": s.row,
    onclick: (e) => { document.querySelectorAll(".story").forEach((x) => x.classList.remove("active")); e.currentTarget.classList.add("active"); openFile(s.split, s.row); },
  }, el("div", { class: `kicker tone-${s.tone}` }, s.title),
     el("div", { class: "what" }, `${s.family || (s.split === "test" ? "clean file" : "no family")}, ${prob(s.probability)}`),
     el("div", { class: "story-why" }, s.text))));
}

function renderResults(rows) {
  const metrics = [["test_tpr_at_1fpr", "TPR at 1% FPR"], ["test_tpr_at_01fpr", "TPR at 0.1% FPR"], ["test_roc_auc", "ROC-AUC"],
                   ["challenge_detection", "Challenge malware caught"]];
  const types = [...new Set(rows.map((r) => r.file_type))];
  const head = el("tr", {}, el("th", {}, "Test metric"), ...types.flatMap((t) => rows.filter((r) => r.file_type === t)
    .map((r) => el("th", {}, `${t === "Dot_Net" ? ".NET" : t}: ${r.model}`))));
  const body = metrics.map(([key, name]) => el("tr", {}, el("td", {}, name), ...types.flatMap((t) => {
    const pair = rows.filter((r) => r.file_type === t);
    const best = Math.max(...pair.map((r) => r[key]));
    return pair.map((r) => el("td", {}, r[key] === best ? el("b", {}, r[key].toFixed(4)) : r[key].toFixed(4)));
  })));
  $("results-table").replaceChildren(el("thead", {}, head), el("tbody", {}, ...body));
}

// ---------- one file ----------
async function openFile(split, row) {
  try { show(await api(`/api/file/${split}/${row}`)); } catch (e) { toast(e.message); }
}
async function randomFile(kind) {
  try { show(await api(`/api/random?split=${state.split}&kind=${encodeURIComponent(kind)}`)); } catch (e) { toast(e.message); }
}
function show(f) {
  state.file = f;
  if (f.split) setSplit(f.split);
  renderVerdict(f); renderCompare(f); renderNeighbours(f); drawMap(); updateWhatif();
}

function renderVerdict(f) {
  const word = f.flagged ? "Malware" : "Clean";
  const truth = f.truth === null ? "Truth unknown" : `Truth: ${f.truth === 1 ? "malware" : "clean"}`;
  const where = f.split ? `${f.split} row ${f.row}, first seen in week ${f.week} (${f.period})` : "pasted record";
  const malware = f.malware_neighbours, n = f.neighbours.length;
  let why = malware === 0 ? `All ${n} most similar training files are clean` : malware === n ? `All ${n} most similar training files are malware`
    : `${malware} of its ${n} most similar training files are malware`;
  why += f.flagged ? ", so the model flags it." : ", so the model lets it through.";
  if (f.antivirus) why += ` No antivirus caught it at first; today ${f.antivirus.detected} of ${f.antivirus.engines} engines do.` +
    (f.antivirus.signed ? " It is digitally signed." : "");
  const p = f.probability, t = f.threshold;
  $("verdict").replaceChildren(
    el("div", { class: "top" },
      el("div", {}, el("span", { class: `badge ${f.outcome.replace(" ", "-")}` }, f.outcome),
        el("div", { class: "word", style: `color:${f.flagged ? COLORS.miss : COLORS.clean}` }, word),
        el("div", { class: "muted" }, truth, f.family ? `, family ${f.family}` : "", ` · ${where}`)),
      el("div", {}, el("div", { class: "big" }, prob(p)), el("div", { class: "muted small", style: "text-align:right" }, "malware probability"))),
    el("div", { class: "bar", role: "img", "aria-label": `Score ${prob(p)} against the threshold ${pct(t)}`,
      style: `background:linear-gradient(90deg,#cdeee1 0%,#cdeee1 ${100 * t}%,#f6d1cb ${100 * t}%,#f6d1cb 100%)` },
      el("div", { class: "mark", style: `left:calc(${Math.min(99.4, 100 * p)}% - 2px)` }), el("div", { class: "thr", style: `left:${100 * t}%` })),
    el("div", { class: "row-between muted small" }, el("span", {}, `0% · this file at ${prob(p)}`), el("span", {}, `flagged above ${pct(t)}`)),
    el("div", { class: "why" }, why),
    f.sha256 ? el("div", { class: "sha" }, `sha256 ${f.sha256}`) : null);
}

function renderCompare(f) {
  const card = (name, p, flagged) => {
    const res = f.truth === 1 ? (flagged ? "Caught" : "Missed") : f.truth === 0 ? (flagged ? "False alarm" : "Correct") : (flagged ? "Flagged" : "Not flagged");
    const good = res === "Caught" || res === "Correct";
    return el("div", { class: "model" }, el("div", { class: "muted small" }, name), el("div", { class: "num" }, prob(p)),
      el("div", { class: "res", style: `color:${good ? COLORS.clean : COLORS.miss}` }, res));
  };
  $("compare").replaceChildren(card("ZeroDrift", f.probability, f.flagged), f.lgbm ? card(f.lgbm.name, f.lgbm.probability, f.lgbm.flagged)
    : el("div", { class: "model muted small" }, f.split ? "Run python -m train.train_lgbm to compare." : "Only ZeroDrift scores pasted records."));
}

function renderNeighbours(f) {
  $("neighbours").replaceChildren(...f.neighbours.map((n) => el("div", { class: `nb ${n.label}` },
    el("b", { class: n.label }, n.label === "malware" ? "Malware" : "Clean"), n.family !== "-" ? ` · ${n.family}` : "", ` · week ${n.week}`,
    el("br"), `similarity ${n.similarity.toFixed(4)}`)));
}

// ---------- controls ----------
function setSplit(split) {
  state.split = split;
  document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.split === split));
}
document.querySelectorAll(".seg-btn").forEach((b) => b.addEventListener("click", () => setSplit(b.dataset.split)));
document.querySelectorAll(".chip-btn").forEach((b) => b.addEventListener("click", () => randomFile(b.dataset.kind)));
document.addEventListener("keydown", (e) => {
  const t = e.target;
  if (e.ctrlKey || e.metaKey || e.altKey || ["INPUT", "TEXTAREA"].includes(t.tagName) || t.isContentEditable) return;
  const kind = { m: "missed malware", c: "caught malware", f: "false alarms", r: "any file" }[e.key.toLowerCase()];
  if (kind && !$("tab-demo").hidden) { e.preventDefault(); randomFile(kind); }
});

let searchTimer;
$("search").addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(runSearch, 250); });
$("search-form").addEventListener("submit", (e) => { e.preventDefault(); runSearch(); });
document.addEventListener("click", (e) => { if (!$("search-form").contains(e.target)) $("search-results").hidden = true; });
async function runSearch() {
  const q = $("search").value.trim(), box = $("search-results");
  if (q.length < 3) { box.hidden = true; return; }
  const found = await api(`/api/search?q=${encodeURIComponent(q)}`);
  box.replaceChildren(...(found.length ? found.map((r) => el("button", { type: "button", onclick: () => { box.hidden = true; openFile(r.split, r.row); } },
    `${r.split} row ${r.row} · ${r.label ? "malware" : "clean"} · ${r.family || "no family"} · ${r.sha256.slice(0, 12)}`))
    : [el("div", { class: "muted small", style: "padding:10px 12px" }, "Nothing found")]));
  box.hidden = false;
}

$("record-go").addEventListener("click", async () => {
  try { show(await api("/api/record", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: $("record").value }) })); }
  catch (e) { toast(e.message); }
});

// ---------- what if ----------
const sliderToFpr = (v) => 0.001 * Math.pow(100, v / 100);   // 0.1% .. 10%, 1% in the middle
let whatifTimer;
$("whatif").addEventListener("input", () => { clearTimeout(whatifTimer); whatifTimer = setTimeout(updateWhatif, 120); });
async function updateWhatif() {
  const fpr = sliderToFpr(+$("whatif").value), f = state.file;
  const where = f && f.split ? `&split=${f.split}&row=${f.row}` : "";
  const w = await api(`/api/whatif?fpr=${fpr}${where}`);
  $("wi-fpr").textContent = pct(w.fpr);
  $("wi-ch").textContent = pct(w.challenge_detection);
  let more = `Threshold ${pct(w.threshold)} · test weeks: ${pct(w.test_tpr)} of malware caught, ${pct(w.test_fpr, 2)} of clean files flagged.`;
  if ("file_flagged" in w) more += w.file_flagged ? " This file would be flagged." : " This file would not be flagged.";
  $("wi-more").textContent = more;
}

// ---------- map ----------
const canvas = $("map"), ctx = canvas.getContext("2d");
function resetView() {
  const m = state.map, xs = m.train.x, ys = m.train.y;
  const bounds = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  state.view = { bounds, zoom: 1, cx: (bounds[0] + bounds[1]) / 2, cy: (bounds[2] + bounds[3]) / 2 };
}
function project(x, y, w, h) {
  const v = state.view, [x0, x1, y0, y1] = v.bounds;
  const s = Math.min(w / (x1 - x0), h / (y1 - y0)) * 0.92 * v.zoom;
  return [w / 2 + (x - v.cx) * s, h / 2 - (y - v.cy) * s, s];
}
function pointsToDraw() {
  const m = state.map, out = [], L = state.layer;
  const tr = m.train;
  for (let i = 0; i < tr.x.length; i++) {
    let color;
    if (L === "label") color = tr.label[i] ? COLORS.malware : COLORS.clean;
    else if (L === "family") color = tr.group[i] >= 0 ? FAMILY_COLORS[tr.group[i]] : COLORS.other;
    else color = COLORS.other;
    out.push({ x: tr.x[i], y: tr.y[i], color, r: 1.8, split: "train", i, family: tr.family[i], week: tr.week[i], label: tr.label[i] });
  }
  if (L === "label") {
    const te = m.test;
    for (let i = 0; i < te.x.length; i++) out.push({ x: te.x[i], y: te.y[i], color: te.label[i] ? COLORS.malware : COLORS.clean, r: 2.6, ring: true,
      split: "test", row: te.row[i], family: te.family[i], week: te.week[i], label: te.label[i], flagged: te.flagged[i] });
  }
  if (L === "challenge") {
    const ch = m.challenge;
    for (let i = 0; i < ch.x.length; i++) out.push({ x: ch.x[i], y: ch.y[i], color: ch.flagged[i] ? COLORS.malware : COLORS.miss, r: 3.6, ring: true,
      split: "challenge", row: ch.row[i], family: ch.family[i], week: ch.week[i], label: 1, flagged: ch.flagged[i] });
  }
  return out;
}
function drawMap() {
  if (!state.map || $("tab-demo").hidden) return;
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  canvas.width = w * dpr; canvas.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  state.points = [];
  for (const p of pointsToDraw()) {
    const [sx, sy] = project(p.x, p.y, w, h);
    if (sx < -5 || sy < -5 || sx > w + 5 || sy > h + 5) continue;
    ctx.globalAlpha = p.ring ? 0.95 : 0.55;
    ctx.fillStyle = p.color;
    ctx.beginPath(); ctx.arc(sx, sy, p.r, 0, 2 * Math.PI); ctx.fill();
    if (p.ring) { ctx.globalAlpha = 1; ctx.strokeStyle = "#fff"; ctx.lineWidth = 0.8; ctx.stroke(); }
    state.points.push({ ...p, sx, sy });
  }
  ctx.globalAlpha = 1;
  const f = state.file;
  if (f && f.position) {
    const [sx, sy] = project(f.position[0], f.position[1], w, h);
    star(sx, sy, 13, 5.5);
  }
}
function star(x, y, outer, inner) {
  ctx.beginPath();
  for (let k = 0; k < 10; k++) {
    const r = k % 2 ? inner : outer, a = -Math.PI / 2 + (k * Math.PI) / 5;
    ctx.lineTo(x + r * Math.cos(a), y + r * Math.sin(a));
  }
  ctx.closePath(); ctx.fillStyle = COLORS.star; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#111827"; ctx.stroke();
}
function renderLegend() {
  const items = state.layer === "label" ? [[COLORS.clean, "Clean"], [COLORS.malware, "Malware"], [null, "Ringed dots: test files (click to open)"]]
    : state.layer === "family" ? [...state.map.families.map((f, i) => [FAMILY_COLORS[i], f]), [COLORS.other, "other files"]]
    : [[COLORS.malware, "Challenge, caught"], [COLORS.miss, "Challenge, missed"], [COLORS.other, "Training files"]];
  $("legend").replaceChildren(...items.map(([c, t]) => el("span", {}, c ? el("i", { style: `background:${c}` }) : null, t)),
    el("span", {}, el("i", { style: `background:${COLORS.star};border:1px solid #111827` }), "This file"));
}
document.querySelectorAll(".layer").forEach((b) => b.addEventListener("click", () => {
  state.layer = b.dataset.layer;
  document.querySelectorAll(".layer").forEach((x) => x.classList.toggle("active", x === b));
  renderLegend(); drawMap();
}));
function nearestPoint(mx, my, max = 8) {
  let best = null, bd = max * max;
  for (const p of state.points) { const d = (p.sx - mx) ** 2 + (p.sy - my) ** 2; if (d < bd) { bd = d; best = p; } }
  return best;
}
let drag = null;
canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, moved: false }; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", (e) => {
  const rect = canvas.getBoundingClientRect(), mx = e.clientX - rect.left, my = e.clientY - rect.top;
  if (drag && state.view) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 2) {
      drag.moved = true; canvas.classList.add("dragging");
      const s = project(0, 0, canvas.clientWidth, canvas.clientHeight)[2];
      state.view.cx -= dx / s; state.view.cy += dy / s; drag.x = e.clientX; drag.y = e.clientY; drawMap();
    }
    return;
  }
  const p = state.points.length ? nearestPoint(mx, my) : null, tip = $("tip");
  if (!p) { tip.hidden = true; return; }
  const who = p.split === "train" ? "Training file" : `${p.split} file, row ${p.row}`;
  const truth = p.label ? "malware" : "clean";
  const extra = p.split === "train" ? "" : p.flagged ? " · flagged" : " · not flagged";
  tip.textContent = `${who} · ${truth}${p.family ? ` · ${p.family}` : ""} · week ${p.week}${extra}${p.split === "train" ? "" : " · click to open"}`;
  tip.style.left = `${Math.min(mx + 12, canvas.clientWidth - 250)}px`; tip.style.top = `${my + 12}px`; tip.hidden = false;
});
canvas.addEventListener("pointerup", (e) => {
  const wasDrag = drag && drag.moved; drag = null; canvas.classList.remove("dragging");
  if (wasDrag) return;
  const rect = canvas.getBoundingClientRect(), p = nearestPoint(e.clientX - rect.left, e.clientY - rect.top);
  if (p && p.split !== "train") openFile(p.split, p.row);
});
canvas.addEventListener("pointerleave", () => { $("tip").hidden = true; });
canvas.addEventListener("wheel", (e) => {
  if (!state.view) return;
  e.preventDefault();
  state.view.zoom = Math.min(40, Math.max(0.5, state.view.zoom * (e.deltaY < 0 ? 1.2 : 1 / 1.2)));
  drawMap();
}, { passive: false });
$("map-reset").addEventListener("click", () => { resetView(); drawMap(); });
window.addEventListener("resize", drawMap);

start().catch((e) => toast(`Could not load: ${e.message}`));
