// The UMAP map of the embedding, drawn on a canvas (about 22,000 real points from results/embedding_map/).
// Drag to pan, pinch or the +/- buttons to zoom, hover for a file's facts, click a test or challenge dot to open it.
"use strict";

const MapView = (() => {
  const { el, $, prob } = ZD;
  // Two palettes, one per theme; the light one is darker so points stay visible on paper.
  const DARK = { clean: "rgba(126,154,148,.55)", caught: "#5eff88", missed: "#ff5c5c", train: "rgba(126,154,148,.35)", test: "rgba(200,255,217,.75)",
    challenge: "#5eff88", dim: "rgba(126,154,148,.16)", star: "#f2a65a", label: "#e6f2ef", outline: "#061217",
    family: ["#5eff88", "#f2a65a", "#7cc4ff", "#ff8fb1", "#ffd166", "#b69cff", "#56e0d0", "#ff5c5c"] };
  const LIGHT = { clean: "rgba(83,107,102,.45)", caught: "#12a150", missed: "#d32f2f", train: "rgba(83,107,102,.3)", test: "rgba(10,125,56,.75)",
    challenge: "#c46a00", dim: "rgba(83,107,102,.13)", star: "#c46a00", label: "#0b191b", outline: "#ffffff",
    family: ["#12a150", "#c46a00", "#1f77d0", "#d6336c", "#8a6d00", "#6f4bd8", "#0f8f80", "#c62828"] };
  const COL = {};
  let FAMILY = [];
  const palette = () => { const p = ZD.isLight() ? LIGHT : DARK; Object.assign(COL, p); FAMILY = p.family; };
  palette();
  window.addEventListener("zd-theme", palette);

  function points(data) {
    const out = [], thr = data.threshold;
    const add = (part, split) => part.x.forEach((x, i) => {
      const label = part.label[i], flagged = part.flagged ? part.flagged[i] : part.logit[i] > thr;
      out.push({ x, y: part.y[i], split, row: part.row[i], label, family: part.family[i], week: part.week[i], logit: part.logit[i], group: part.group ? part.group[i] : -1,
        outcome: label ? (flagged ? "caught" : "missed") : (flagged ? "false alarm" : "clean") });
    });
    add(data.train, "train"); add(data.test, "test"); add(data.challenge, "challenge");
    return out;
  }

  function create(box, data, { onOpen, focus, compact } = {}) {
    const canvas = box.querySelector("canvas") || box.appendChild(el("canvas", { role: "img", "aria-label": "UMAP map of the embedding" }));
    const ctx = canvas.getContext("2d"), tip = box.querySelector(".tip");
    const pts = points(data), thrP = 1 / (1 + Math.exp(-data.threshold));
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
    const bounds = { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
    const state = { layer: "label", missed: false, zoom: 1, cx: (bounds.x0 + bounds.x1) / 2, cy: (bounds.y0 + bounds.y1) / 2, focus: null, screen: [] };

    function scale() {
      const w = canvas.clientWidth, h = canvas.clientHeight;
      return Math.min(w / (bounds.x1 - bounds.x0), h / (bounds.y1 - bounds.y0)) * 0.9 * state.zoom;
    }
    function toScreen(x, y) {
      const s = scale();
      return [canvas.clientWidth / 2 + (x - state.cx) * s, canvas.clientHeight / 2 - (y - state.cy) * s];
    }
    function colour(p) {
      if (state.missed) return p.split === "challenge" && p.outcome === "missed" ? COL.missed : COL.dim;
      if (state.layer === "family") return p.split === "train" && p.group >= 0 ? FAMILY[p.group] : COL.dim;
      if (state.layer === "split") return COL[p.split];
      if (p.split === "train") return p.label ? COL.caught : COL.clean;
      return p.outcome === "missed" ? COL.missed : p.outcome === "caught" ? COL.caught : p.outcome === "false alarm" ? COL.missed : COL.clean;
    }
    function draw() {
      const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
      if (!w || !h) return;
      if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      state.screen = [];
      const r = compact ? 1.4 : 1.7;
      // training first, then test, then challenge on top; missed files as rings
      for (const pass of ["train", "test", "challenge"]) {
        for (const p of pts) {
          if (p.split !== pass) continue;
          const [sx, sy] = toScreen(p.x, p.y);
          if (sx < -4 || sy < -4 || sx > w + 4 || sy > h + 4) continue;
          const c = colour(p), ring = pass !== "train" && (p.outcome === "missed" || p.outcome === "false alarm") && c !== COL.dim;
          ctx.beginPath();
          ctx.arc(sx, sy, pass === "train" ? r : ring ? 3.2 : 2.4, 0, Math.PI * 2);
          if (ring) { ctx.strokeStyle = c; ctx.lineWidth = 1.5; ctx.stroke(); } else { ctx.fillStyle = c; ctx.fill(); }
          if (pass !== "train" || !compact) state.screen.push([sx, sy, p]);
        }
      }
      if (state.focus) drawFocus(w, h);
    }
    function drawFocus() {
      const f = state.focus;
      if (f.neighbours) f.neighbours.forEach((n, i) => {
        const [x, y] = toScreen(n.x, n.y);
        ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fillStyle = "#fff"; ctx.fill();
        ctx.fillStyle = COL.label; ctx.font = "11px 'JetBrains Mono', monospace"; ctx.fillText(String(i + 1), x + 7, y - 6);
      });
      const [x, y] = toScreen(f.x, f.y);
      ctx.beginPath();
      for (let k = 0; k < 10; k++) { const rr = k % 2 ? 5 : 12, a = -Math.PI / 2 + (k * Math.PI) / 5; ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); }
      ctx.closePath(); ctx.fillStyle = COL.star; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = COL.outline; ctx.stroke();
      ctx.fillStyle = COL.star; ctx.font = "12px 'JetBrains Mono', monospace"; ctx.fillText("this file", x + 14, y + 16);
    }
    function nearest(mx, my, max = 10) {
      let best = null, bd = max * max;
      for (const [sx, sy, p] of state.screen) { const d = (sx - mx) ** 2 + (sy - my) ** 2; if (d < bd) { bd = d; best = p; } }
      return best;
    }
    function showTip(p, mx, my) {
      if (!tip) return;
      if (!p) { tip.hidden = true; return; }
      const head = p.split === "train" ? `training · ${p.label ? "malware" : "clean"} · week ${p.week}` : `${p.outcome} · ${p.split} · week ${p.week}`;
      tip.replaceChildren(el("div", { style: `color:${p.outcome === "missed" || p.outcome === "false alarm" ? "var(--danger)" : "var(--accent)"};text-transform:uppercase;letter-spacing:.06em`, text: head }),
        el("div", { text: `logit ${p.logit.toFixed(2)} · P(malware) ${prob(1 / (1 + Math.exp(-p.logit)))}` }),
        el("div", { class: "t", text: `${p.family ? `family ${p.family} · ` : ""}threshold ${data.threshold.toFixed(2)} (P ${thrP.toFixed(2)})` }),
        p.split !== "train" && onOpen ? el("div", { class: "t", text: "click to open in the Explorer" }) : null);
      tip.style.left = `${Math.max(8, Math.min(mx + 14, canvas.clientWidth - 296))}px`;
      tip.style.top = `${Math.max(8, Math.min(my + 14, canvas.clientHeight - 110))}px`;
      tip.hidden = false;
    }

    // ---- pointer: drag to pan, two fingers to pinch ----
    const active = new Map();
    let moved = false, pinch = null;
    canvas.addEventListener("pointerdown", (e) => { canvas.setPointerCapture(e.pointerId); active.set(e.pointerId, [e.clientX, e.clientY]); moved = false;
      if (active.size === 2) { const [a, b] = [...active.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), zoom: state.zoom }; } });
    canvas.addEventListener("pointermove", (e) => {
      const rect = canvas.getBoundingClientRect(), mx = e.clientX - rect.left, my = e.clientY - rect.top;
      if (active.has(e.pointerId)) {
        const [px, py] = active.get(e.pointerId);
        active.set(e.pointerId, [e.clientX, e.clientY]);
        if (active.size === 2 && pinch) {
          const [a, b] = [...active.values()];
          state.zoom = Math.min(40, Math.max(0.6, pinch.zoom * Math.hypot(a[0] - b[0], a[1] - b[1]) / pinch.d)); moved = true; draw(); return;
        }
        const dx = e.clientX - px, dy = e.clientY - py;
        if (Math.abs(dx) + Math.abs(dy) > 1) { moved = true; canvas.classList.add("drag"); const s = scale(); state.cx -= dx / s; state.cy += dy / s; draw(); }
        return;
      }
      showTip(nearest(mx, my), mx, my);
    });
    const end = (e) => {
      const wasMoved = moved;
      active.delete(e.pointerId); if (active.size < 2) pinch = null; canvas.classList.remove("drag");
      if (e.type === "pointerup" && !wasMoved && onOpen) {
        const rect = canvas.getBoundingClientRect(), p = nearest(e.clientX - rect.left, e.clientY - rect.top, 14);
        if (p && p.split !== "train") onOpen(p.split, p.row);
        else if (p) showTip(p, e.clientX - rect.left, e.clientY - rect.top);
      }
    };
    canvas.addEventListener("pointerup", end); canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("pointerleave", () => { if (tip) tip.hidden = true; });
    canvas.addEventListener("wheel", (e) => {   // zoom with ctrl/cmd + wheel (and trackpad pinch); plain wheel scrolls the page
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault(); zoomBy(e.deltaY < 0 ? 1.15 : 1 / 1.15);
    }, { passive: false });
    const zoomBy = (f) => { state.zoom = Math.min(40, Math.max(0.6, state.zoom * f)); draw(); };
    const zin = box.querySelector("#zoom-in, .zoom-in"), zout = box.querySelector("#zoom-out, .zoom-out"), zreset = box.querySelector("#zoom-reset, .zoom-reset");
    if (zin) zin.addEventListener("click", () => zoomBy(1.5));
    if (zout) zout.addEventListener("click", () => zoomBy(1 / 1.5));
    if (zreset) zreset.addEventListener("click", () => { state.zoom = 1; state.cx = (bounds.x0 + bounds.x1) / 2; state.cy = (bounds.y0 + bounds.y1) / 2; if (state.focus) center(state.focus, focusZoom); draw(); });
    new ResizeObserver(draw).observe(box);

    // ---- home page controls ----
    const layerGroup = $("#map-layer"), missedBtn = $("#map-missed"), legendBox = $("#map-legend");
    function legend() {
      if (!legendBox) return;
      const items = state.missed ? [[COL.missed, "Challenge malware, missed", true], [COL.dim, "Every other file"]]
        : state.layer === "family" ? [...data.families.map((f, i) => [FAMILY[i], f]), [COL.dim, "Other files"]]
        : state.layer === "split" ? [[COL.train, "Training sample"], [COL.test, "Test sample"], [COL.challenge, "Challenge set"]]
        : [[COL.clean, "Clean"], [COL.caught, "Malware, caught"], [COL.missed, "Malware missed, or false alarm", true]];
      legendBox.replaceChildren(...items.map(([c, t, ring]) => el("span", {}, el("i", { class: ring ? "ring" : "", style: ring ? `border-color:${c}` : `background:${c}` }), t)));
    }
    if (layerGroup && !compact) ZD.toggle(layerGroup, (v) => { state.layer = v; state.missed = false; if (missedBtn) missedBtn.setAttribute("aria-pressed", "false"); legend(); draw(); })("label");
    if (missedBtn && !compact) missedBtn.addEventListener("click", () => { state.missed = !state.missed; missedBtn.setAttribute("aria-pressed", String(state.missed)); legend(); draw(); });
    const tableBtn = $("#map-table-btn"), tableBox = $("#map-table");
    if (tableBtn && tableBox && !compact) {
      let page = 0, key = "logit", dir = 1;
      const rows = pts.filter((p) => p.split !== "train");
      const render = () => {
        const sorted = rows.slice().sort((a, b) => (a[key] > b[key] ? dir : a[key] < b[key] ? -dir : 0));
        const per = 50, pages = Math.ceil(sorted.length / per), part = sorted.slice(page * per, page * per + per);
        const th = (k, t) => el("th", { scope: "col" }, el("button", { class: "chip", style: "min-height:32px", "aria-label": `Sort by ${t}`, onclick: () => { dir = key === k ? -dir : 1; key = k; page = 0; render(); } }, t + (key === k ? (dir > 0 ? " ↑" : " ↓") : "")));
        tableBox.replaceChildren(el("div", { class: "table-wrap", style: "margin-top:14px" }, el("table", { class: "data-table" },
          el("thead", {}, el("tr", {}, th("split", "Split"), th("outcome", "Outcome"), th("family", "Family"), th("week", "Week"), th("logit", "Logit"))),
          el("tbody", {}, part.map((p) => el("tr", {}, el("th", { scope: "row" }, el("a", { href: `/explorer?split=${p.split}&row=${p.row}`, text: `${p.split} #${p.row}` })),
            el("td", { text: p.outcome }), el("td", { text: p.family || "–" }), el("td", { text: p.week }), el("td", { text: p.logit.toFixed(2) })))))),
          el("div", { class: "pager" }, el("button", { class: "chip", disabled: page === 0, onclick: () => { page -= 1; render(); }, text: "Previous" }),
            `Page ${page + 1} of ${pages} · ${rows.length.toLocaleString()} test and challenge points`,
            el("button", { class: "chip", disabled: page >= pages - 1, onclick: () => { page += 1; render(); }, text: "Next" })));
      };
      tableBtn.addEventListener("click", () => { const on = tableBtn.getAttribute("aria-pressed") !== "true"; tableBtn.setAttribute("aria-pressed", String(on)); tableBox.hidden = !on; if (on) render(); });
    }
    legend();

    // ---- Explorer: centre on one file and its nearest training files ----
    let focusZoom = 1;
    function center(f, z) { state.cx = f.x; state.cy = f.y; state.zoom = z; }
    function setFocus(position, neighbours, z = 3.2) {
      if (!position) { state.focus = null; draw(); return; }
      state.focus = { x: position[0], y: position[1], neighbours };
      focusZoom = z; center(state.focus, z); draw();
    }
    // position of a training row on the map, for the neighbour markers
    const trainIndex = new Map();
    data.train.row.forEach((r, i) => trainIndex.set(r, i));
    const trainXY = (row) => { const i = trainIndex.get(row); return i === undefined ? null : { x: data.train.x[i], y: data.train.y[i] }; };

    window.addEventListener("zd-theme", () => { legend(); draw(); });
    draw();
    return { draw, setFocus, trainXY };
  }

  return { create };
})();
