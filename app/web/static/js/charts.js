// Charts drawn in the page from the CSV-derived data, in SVG at the container's real width (so the text never
// shrinks below its set size), redrawn on resize. Every chart has a table view with the same numbers.
"use strict";

const Charts = (() => {
  const { svg, el } = ZD;
  // Colours come from the CSS tokens, so the charts follow the light / dark theme.
  const C = {};
  const palette = () => Object.assign(C, { zerodrift: ZD.css("--series-zd"), lgbm: ZD.css("--lgbm"), grid: ZD.css("--line"), axis: ZD.css("--line-2"),
    danger: ZD.css("--danger"), grey: ZD.css("--grey-bar"), text: ZD.css("--text-2") });
  palette();
  window.addEventListener("zd-theme", palette);
  const NAMES = { zerodrift: "ZeroDrift", lgbm: "LightGBM" };

  function legend(keys) {
    return el("div", { class: "legend" }, keys.map((k) => el("span", {}, el("i", { style: `background:${C[k]}` }), NAMES[k])));
  }
  function niceRange(values, pad, floor, ceil) {
    let lo = Math.min(...values), hi = Math.max(...values);
    const span = Math.max(hi - lo, 0.02);
    lo = Math.max(floor, lo - span * pad); hi = Math.min(ceil, hi + span * pad);
    return [lo, hi];
  }
  function ticks(lo, hi, n) {
    const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function animate(root, done) {
    const pending = [...root.querySelectorAll(".draw, .grow, .growx")];
    if (done) return;
    pending.forEach((n) => n.classList.add("pending"));
    ZD.onView(root, (instant) => {
      if (instant) { pending.forEach((n) => n.classList.remove("pending")); return; }
      requestAnimationFrame(() => pending.forEach((n) => { n.classList.remove("pending"); n.classList.add("go"); }));
    });
  }

  // ----- weekly line chart -----
  function line(box, { weeks, series, format, mark, drawn }) {
    const W = Math.max(300, box.clientWidth - 36), H = W < 520 ? 260 : 320;
    const m = { l: 46, r: 14, t: mark ? 30 : 14, b: 30 };
    const all = Object.values(series).flat();
    const [lo, hi] = niceRange(all, 0.25, 0, 1);
    const x = (i) => m.l + (i / (weeks.length - 1)) * (W - m.l - m.r);
    const y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
    const g = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": "Line chart of the weekly results; the table view has the numbers" });
    for (const t of ticks(lo, hi, 5)) {
      g.append(svg("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: C.grid }),
        svg("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end", text: format(t) }));
    }
    const every = W < 520 ? 3 : 1;
    weeks.forEach((w, i) => { if (i % every === 0 || i === weeks.length - 1) g.append(svg("text", { x: x(i), y: H - 8, "text-anchor": "middle", text: w })); });
    if (mark !== undefined && mark !== null) {
      const i = weeks.indexOf(mark);
      g.append(svg("line", { x1: x(i), x2: x(i), y1: m.t - 18, y2: H - m.b, stroke: C.danger, "stroke-dasharray": "4 4" }),
        svg("text", { x: x(i) + (x(i) + 190 > W ? -10 : 10), y: m.t - 8, "text-anchor": x(i) + 190 > W ? "end" : "start", style: `fill:${C.danger}`, text: W < 520 ? `wk ${mark} dip` : `week ${mark}: both models dip` }));
    }
    for (const [key, vals] of Object.entries(series)) {
      const d = vals.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
      const path = svg("path", { d, fill: "none", stroke: C[key], "stroke-width": 2, class: "draw" });
      path.style.setProperty("--len", 3000);
      g.append(path, ...vals.map((v, i) => svg("circle", { cx: x(i), cy: y(v), r: 3.5, fill: C[key] }, svg("title", { text: `${NAMES[key]} week ${weeks[i]}: ${format(v)}` }))));
    }
    box.replaceChildren(legend(Object.keys(series)), g);
    animate(box, drawn);
  }

  // ----- grouped bars (how models age) -----
  function bars(box, { groups, series, format, drawn }) {
    const W = Math.max(300, box.clientWidth - 36), H = W < 520 ? 260 : 300, m = { l: 44, r: 8, t: 24, b: 30 };
    const all = Object.values(series).flat();
    const lo = 0, hi = Math.min(1, Math.max(...all) * 1.15);
    const y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
    const gw = (W - m.l - m.r) / groups.length, narrow = gw < 110, bw = Math.min(30, narrow ? gw * 0.3 : gw / 4);
    const g = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": "Bar chart; the table view has the numbers" });
    for (const t of ticks(lo, hi, 4)) g.append(svg("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: C.grid }), svg("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end", text: format(t) }));
    groups.forEach((name, i) => {
      const cx = m.l + gw * (i + 0.5);
      // On narrow screens the group label drops its first word ("weeks 17-28" -> "17-28") and the two
      // value labels are stacked when they would overlap, so the text stays at full size.
      g.append(svg("text", { x: cx, y: H - 8, "text-anchor": "middle", text: narrow ? name.replace(/^\S+\s+/, "") : name }));
      const entries = Object.entries(series), ly = entries.map(([, vals]) => y(vals[i]) - 6);
      if (narrow && ly.length === 2 && Math.abs(ly[0] - ly[1]) < 14) {
        const top = ly[0] < ly[1] ? 0 : 1;
        ly[top] = ly[1 - top] - 14;
      }
      entries.forEach(([key, vals], j) => {
        const bx = cx + (j - 0.5) * (bw + 4) - bw / 2;
        g.append(svg("rect", { x: bx, y: y(vals[i]), width: bw, height: y(lo) - y(vals[i]), fill: C[key], rx: 2, class: "grow" }, svg("title", { text: `${NAMES[key]} ${name}: ${format(vals[i])}` })),
          svg("text", { x: bx + bw / 2, y: ly[j], "text-anchor": "middle", style: `fill:${C[key]}`, text: format(vals[i], true) }));
      });
    });
    box.replaceChildren(legend(Object.keys(series)), g);
    animate(box, drawn);
  }

  // ----- horizontal bars with 95% CI (continual learning) -----
  function ci(box, { rows, headline, drawn }) {
    const W = Math.max(300, box.clientWidth - 36), narrow = W < 620;
    const labelW = narrow ? 0 : 230, rowH = narrow ? 52 : 40, m = { t: 12, b: 40, r: narrow ? 70 : 140 };
    const H = m.t + rows.length * rowH + m.b;
    const lo = Math.min(0, ...rows.map((r) => r.ci_low)), hi = Math.max(...rows.map((r) => r.ci_high));
    const x0 = labelW + 12, x = (v) => x0 + ((v - lo) / (hi - lo)) * (W - x0 - m.r);
    const g = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": "Gain over the frozen model with 95% confidence intervals; the table view has the numbers" });
    for (const t of ticks(lo, hi, narrow ? 4 : 7)) g.append(svg("line", { x1: x(t), x2: x(t), y1: m.t, y2: H - m.b + 4, stroke: C.grid }), svg("text", { x: x(t), y: H - m.b + 20, "text-anchor": "middle", text: (100 * t).toFixed(0) }));
    g.append(svg("line", { x1: x(0), x2: x(0), y1: m.t, y2: H - m.b + 4, stroke: C.axis }),
      svg("text", { x: W - m.r, y: H - 4, "text-anchor": "end", text: "gain in TPR at 1% FPR, points" }));
    rows.forEach((r, i) => {
      const top = m.t + i * rowH + (narrow ? 18 : 6), h = narrow ? 18 : 22, mid = top + h / 2, hl = r.run === headline;
      const color = hl ? C.zerodrift : C.grey;
      if (narrow) g.append(svg("text", { x: x0, y: top - 6, style: hl ? `fill:${C.zerodrift}` : `fill:${C.text}`, text: r.label }));
      else g.append(svg("text", { x: labelW, y: mid + 4, "text-anchor": "end", style: hl ? `fill:${C.zerodrift}` : `fill:${C.text}`, text: r.label }));
      const a = x(Math.min(0, r.diff)), b = x(Math.max(0, r.diff));
      g.append(svg("rect", { x: a, y: top, width: Math.max(1, b - a), height: h, rx: 3, fill: color, opacity: hl ? 1 : 0.85, class: "growx" }, svg("title", { text: `${r.label}: ${ZD.pts(r.diff)} points, 95% CI ${ZD.pts(r.ci_low)} to ${ZD.pts(r.ci_high)}` })),
        svg("line", { x1: x(r.ci_low), x2: x(r.ci_high), y1: mid, y2: mid, stroke: "#fff", "stroke-width": 1.5 }),
        svg("line", { x1: x(r.ci_low), x2: x(r.ci_low), y1: mid - 6, y2: mid + 6, stroke: "#fff", "stroke-width": 1.5 }),
        svg("line", { x1: x(r.ci_high), x2: x(r.ci_high), y1: mid - 6, y2: mid + 6, stroke: "#fff", "stroke-width": 1.5 }),
        svg("text", { x: x(r.ci_high) + 8, y: mid + 4, style: hl ? `fill:${C.zerodrift}` : "", text: narrow ? ZD.pts(r.diff) : `${ZD.pts(r.diff)}  [${(100 * r.ci_low).toFixed(1)}, ${(100 * r.ci_high).toFixed(1)}]` }));
    });
    box.replaceChildren(g);
    animate(box, drawn);
  }

  function table(box, head, rows) {
    box.replaceChildren(el("div", { class: "table-wrap" }, el("table", { class: "data-table" },
      el("thead", {}, el("tr", {}, head.map((h) => el("th", { scope: "col", text: h })))),
      el("tbody", {}, rows.map((r) => el("tr", {}, r.map((c, i) => el(i ? "td" : "th", i ? { text: c } : { scope: "row", text: c }))))))));
  }

  // Redraw on width changes; charts keep their "already drawn" state so they do not animate twice.
  function responsive(box, render) {
    let width = 0, drawn = false;
    const run = () => { if (box.clientWidth && box.clientWidth !== width) { width = box.clientWidth; render(drawn); drawn = true; } };
    new ResizeObserver(run).observe(box);
    window.addEventListener("zd-theme", () => { if (drawn) render(true); });
    return () => { width = 0; render(true); width = box.clientWidth; };
  }

  return { C, NAMES, line, bars, ci, table, responsive };
})();
