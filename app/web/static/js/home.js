// The story page. Every number comes from /api/site (built from results/ by app/web/site_data.py) or /api/map.
"use strict";

(async () => {
  const { el, $, $$, pct, prob, pts, typeName, reduced } = ZD;
  ZD.menu();
  ZD.reveals();
  spy();

  let site;
  try { site = await ZD.api("/api/site"); } catch (e) { ZD.toast(`Could not load the results: ${e.message}`); return; }
  const net = "Dot_Net";

  $$("[data-src]").forEach((n) => { n.textContent = `// ${site.sources[n.dataset.src]}`; });
  hero(site);
  stats(site);
  problem(site);
  results(site);
  drift(site);
  ageing(site);
  continual(site);
  fails(site);
  // Big numbers count up once when they scroll into view (spec: 900 ms, never re-triggered).
  ["#st-gain", "#st-fpr", ".fact .big", "#age-worst", "#age-retrain", "#ba-f-tpr", "#ba-f-fpr", "#ba-u-tpr", "#ba-u-fpr", "#cause-big"]
    .forEach((q) => $$(q).forEach(ZD.countUp));
  mapSection(site);

  // ---------------- hero ----------------
  function hero(s) {
    // Console rail: the real weekly rows, typed in once, with the week of the false-alarm spike in red.
    const w = s.weekly[net], m = w.models.zerodrift, body = $("#rail-body");
    $("#rail-type").textContent = typeName(net);
    const spike = m.week[m.fpr.indexOf(Math.max(...m.fpr))];
    const rows = m.week.map((wk, i) => [
      el("span", { class: "muted", text: `wk ${wk}  ` }), el("span", { class: "g", text: `tpr@1% ${m.tpr_at_1fpr[i].toFixed(4)}  ` }),
      el("span", { class: wk === spike ? "r" : "", text: `fpr ${m.fpr[i].toFixed(4)}` }), "\n"]);
    rows.push([el("span", { class: "r", text: `> week ${spike}: false alarms spike to ${pct(Math.max(...m.fpr), 2)}` })]);
    const cursor = el("span", { class: "cursor", "aria-hidden": "true" });
    if (reduced.matches) body.append(...rows.flat(), cursor);
    else {
      let i = 0;
      setTimeout(function next() {
        if (i < rows.length) { body.append(...rows[i++]); setTimeout(next, 70); } else body.append(cursor);
      }, 1200);
    }

    // Boxes on the photo: real challenge files with both verdicts.
    // Desktop spots are % of the hero (from the Figma frame); phone spots are % of the photo band under the copy.
    const spots = [[25.8, 68.7], [52.8, 63.6], [75.7, 72.6]], phoneSpots = [[8, 60], [40, 26], [70, 64]];
    const flags = $("#flags"), tip = el("div", { class: "tip", hidden: true, role: "tooltip", id: "flag-tip" });
    flags.append(tip);
    s.hero.forEach((f, i) => {
      const lg = f.lgbm || { probability: NaN, flagged: false };
      const isLgbm = f.label === "LGBM ONLY";
      const tagText = `${f.label} · p ${(isLgbm ? lg.probability : f.probability).toFixed(2)}`;
      const b = el("button", { class: `flag${isLgbm ? " lgbm" : ""}`, style: `--x:${spots[i][0]}%;--y:${spots[i][1]}%;--mx:${phoneSpots[i][0]}%;--my:${phoneSpots[i][1]}%`, "aria-describedby": "flag-tip",
        "aria-label": `Challenge file ${f.sha256.slice(0, 10)}, ${f.family || "no family"}: ZeroDrift ${f.flagged ? "flags it" : "misses it"} at ${prob(f.probability)}, LightGBM ${lg.flagged ? "flags it" : "misses it"} at ${prob(lg.probability)}` },
        el("span", { class: "tag", "aria-hidden": "true", text: tagText }));
      const show = () => {
        const lgFirst = lg.flagged && !f.flagged;
        const zdLine = el("div", {}, "ZeroDrift: ", el(f.flagged && !lgFirst ? "b" : "span", { text: `${f.flagged ? "flagged" : "missed"} · ${prob(f.probability)}` }));
        const lgLine = el("div", {}, "LightGBM: ", el(lg.flagged ? "b" : "span", { text: `${lg.flagged ? "flagged" : "missed"} · ${prob(lg.probability)}` }));
        tip.replaceChildren(el("div", { class: "t", text: `challenge file · week ${f.week}` }), el("div", { text: f.sha256.slice(0, 16) }),
          el("div", { text: `family ${f.family || "none"}` }), ...(lgFirst ? [lgLine, zdLine] : [zdLine, lgLine]));
        const r = b.getBoundingClientRect(), h = (inBand() ? flags : $(".hero")).getBoundingClientRect();
        tip.style.left = `${Math.max(0, Math.min(r.left - h.left, h.width - 290))}px`;
        tip.style.top = `${r.bottom - h.top + 10}px`;
        tip.hidden = false;
      };
      const hide = () => { tip.hidden = true; };
      b.addEventListener("mouseenter", show); b.addEventListener("mouseleave", hide);
      b.addEventListener("focus", show); b.addEventListener("blur", hide);
      b.addEventListener("click", () => (tip.hidden ? show() : hide()));
      b.style.opacity = reduced.matches ? 1 : 0;
      flags.append(b);
    });
    layoutBand();
    window.addEventListener("resize", layoutBand);
    scan($$(".flag", flags));
    pixels();
  }

  // Below 1100 px (see site.css) the flags sit in their own band under the copy, and the photo is cut to end there.
  function inBand() { return getComputedStyle($("#flags")).position !== "static"; }
  function layoutBand() {
    const hero = $(".hero"), flags = $("#flags");
    if (inBand()) hero.style.setProperty("--band-end", `${flags.offsetTop + flags.offsetHeight}px`);
    else hero.style.removeProperty("--band-end");
  }

  function scan(flagEls) {
    const line = $("#scan"), heroEl = $(".hero"), flags = $("#flags");
    const top = () => (inBand() ? flags.offsetTop : 56);
    const bottom = () => (inBand() ? flags.offsetTop + flags.offsetHeight : heroEl.clientHeight - 80);
    const flagTop = (f) => (inBand() ? flags.offsetTop : 0) + f.offsetTop;
    if (reduced.matches) { line.style.transform = `translateY(${Math.round(inBand() ? (top() + bottom()) / 2 : heroEl.clientHeight * 0.61)}px)`; flagEls.forEach((f) => { f.style.opacity = 1; }); return; }
    line.style.opacity = 0;
    setTimeout(() => {
      line.style.opacity = 1;
      const anim = line.animate([{ transform: `translateY(${top()}px)` }, { transform: `translateY(${bottom()}px)` }],
        { duration: 5000, easing: "cubic-bezier(0.23, 1, 0.32, 1)", direction: "alternate", iterations: 2, fill: "forwards" });
      const shown = new Set();
      (function watch() {   // flags fade in as the line first passes them
        const y = new DOMMatrixReadOnly(getComputedStyle(line).transform).m42;
        flagEls.forEach((f) => { if (!shown.has(f) && y >= flagTop(f)) { shown.add(f); f.animate([{ opacity: 0, transform: "scale(.96)" }, { opacity: 1, transform: "none" }], { duration: 300, fill: "forwards" }); f.style.opacity = 1; } });
        if (shown.size < flagEls.length && anim.playState === "running") requestAnimationFrame(watch);
        else flagEls.forEach((f) => { f.style.opacity = 1; });
      })();
      let loops = 0;
      anim.onfinish = function again() {   // sweep down and back, rest 1.5 s, repeat
        loops += 1;
        setTimeout(() => { const a = line.animate(anim.effect.getKeyframes(), { duration: 5000, easing: "cubic-bezier(0.23, 1, 0.32, 1)", direction: "alternate", iterations: 2, fill: "forwards" }); a.onfinish = again; }, 1500);
      };
    }, 2000);
  }

  function pixels() {
    const canvas = $("#pixels"), ctx = canvas.getContext("2d"), size = 24, rows = 4;
    let cols = 0, cur = [], target = [], visible = true, last = 0;
    const weight = (r) => Math.max(0, 1 - Math.abs(r - 1.5) / 2.2);
    function setup() {
      const dpr = window.devicePixelRatio || 1;
      cols = Math.ceil(canvas.clientWidth / size);
      canvas.width = canvas.clientWidth * dpr; canvas.height = rows * size * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      cur = Array.from({ length: rows * cols }, (_, i) => Math.random() * 0.28 * weight(Math.floor(i / cols)));
      target = cur.slice();
      draw();
    }
    function draw() {
      ctx.clearRect(0, 0, canvas.clientWidth, rows * size);
      cur.forEach((a, i) => { if (a > 0.01) { ctx.fillStyle = `rgba(94,255,136,${a.toFixed(3)})`; ctx.fillRect((i % cols) * size, Math.floor(i / cols) * size, size, size); } });
    }
    function tick(t) {
      if (visible && !document.hidden && t - last > 80) {     // about 12 frames a second
        if (t % 160 < 90) for (let k = 0; k < cur.length * 0.15; k++) { const i = (Math.random() * cur.length) | 0; target[i] = Math.random() * 0.28 * weight(Math.floor(i / cols)); }
        cur = cur.map((a, i) => a + (target[i] - a) * 0.5);
        draw(); last = t;
      }
      requestAnimationFrame(tick);
    }
    setup();
    window.addEventListener("resize", setup);
    if (reduced.matches) return;
    new IntersectionObserver((e) => { visible = e[0].isIntersecting; }).observe(canvas);
    canvas.style.opacity = 0;
    setTimeout(() => { canvas.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 400, fill: "forwards" }); requestAnimationFrame(tick); }, 1600);
  }

  // ---------------- stat cards + problem ----------------
  function stats(s) {
    const c = s.continual, r = s.results;
    $("#st-gain").textContent = `${pts(c.headline.diff)} pts`;
    $("#st-gain-p").textContent = `95% CI ${(100 * c.headline.ci_low).toFixed(1)} to ${(100 * c.headline.ci_high).toFixed(1)}, weeks 33-64. Updating on a random 2.5% slice per 4-week block.`;
    $("#st-fpr").textContent = `${pct(c.frozen.fpr)} → ${pct(c.updated.fpr)}`;
    $("#st-fpr-p").textContent = `Most of the drop is recalibration: re-setting the threshold alone gives ${pct(c.threshold_only.fpr)}.`;
    const wins = Object.values(r).every((t) => t.rows.every((row) => row.winner === "lgbm"));
    $("#st-lgbm-p").textContent = wins ? "ZeroDrift does not beat it on any of the four metrics in either file type." : "LightGBM wins most rows; see the results table.";
  }

  function problem(s) {
    const zdNet = s.results[net].rows.find((r) => r.key === "challenge_detection").values;
    const items = [
      [pct(zdNet.zerodrift), "Challenge-set malware caught", `Malware no antivirus flagged when first scanned (.NET, ZeroDrift). LightGBM catches ${pct(zdNet.lgbm)}.`],
      [`${pct(s.drift_cause.baseline_fpr)} → ${pct(s.drift_cause.shock_fpr)}`, "False alarms after the week-31 shock", "A frozen detector on clean files, before vs after the drift shock (.NET)."],
      [pct(s.horizon.worst_block.fpr.zerodrift), "False alarms once a model ages", `Trained on weeks 1-12, tested on weeks ${s.horizon.worst_block.test_weeks}: it held up for about three months, then false alarms jumped.`],
    ];
    $("#facts").replaceChildren(...items.map(([big, h, p], i) => el("div", { class: "fact reveal go" },
      el("span", { class: "n", text: `.0${i + 1}` }), el("div", { class: "big", text: big }), el("div", {}, el("h3", { text: h }), el("p", { text: p })))));
  }

  // ---------------- results ----------------
  function results(s) {
    const fmt = (v, f) => (f === "dec4" ? v.toFixed(4) : pct(v, 2));
    const render = (type) => {
      const t = s.results[type];
      $("#results-table").replaceChildren($("#results-table caption"),
        el("thead", {}, el("tr", {}, el("th", { scope: "col", text: "Metric" }), el("th", { scope: "col", class: "zd" }, el("span", { class: "long", text: "ZeroDrift" }), el("span", { class: "short", text: "ZD" })),
          el("th", { scope: "col", class: "lg" }, el("span", { class: "long", text: "LightGBM" }), el("span", { class: "short", text: "LGBM" })))),
        el("tbody", {}, t.rows.map((r) => el("tr", {},
          el("td", {}, r.label, el("small", { text: r.note })),
          el("td", { class: `zd${r.winner === "zerodrift" ? " win" : ""}`, text: fmt(r.values.zerodrift, r.format) }),
          el("td", { class: `lg${r.winner === "lgbm" ? " win" : ""}`, text: fmt(r.values.lgbm, r.format) })))));
    };
    const wins = (type) => s.results[type].rows.filter((r) => r.winner === "lgbm").length;
    $("#howto-lead").textContent = `Bold = best value in the row. LightGBM takes ${wins(net)} of 4 rows in .NET, and ${wins("Win64")} of 4 in Win64.`;
    $("#howto-official").textContent = `lgbm_official (EMBER2024's tuned settings) is only a footnote: .NET TPR at 1% FPR ${pct(s.results[net].lgbm_official_tpr_at_1fpr, 2)}.`;
    ZD.toggle($("#results-type"), render)(net);
  }

  // ---------------- drift over time ----------------
  function drift(s) {
    const box = $("#drift-chart"), names = { tpr_at_1fpr: "TPR at 1% FPR", fpr: "False-alarm rate", f1: "F1" };
    let metric = "tpr_at_1fpr", type = net, asTable = false;
    $("#dip-week").textContent = s.weekly[net].dip_week;
    const render = (drawn) => {
      const w = s.weekly[type];
      $("#drift-title-label").textContent = `${names[metric]} · weeks ${w.weeks[0]}-${w.weeks.at(-1)} · ${typeName(type)}`;
      const fmt = metric === "f1" ? (v) => v.toFixed(3) : (v) => pct(v, metric === "fpr" ? 1 : 0);
      if (asTable) return Charts.table(box, ["Week", "ZeroDrift", "LightGBM"], w.weeks.map((wk, i) => [wk, ...["zerodrift", "lgbm"].map((m) => (metric === "f1" ? w.models[m][metric][i].toFixed(4) : pct(w.models[m][metric][i], 2)))]));
      Charts.line(box, { weeks: w.weeks, series: { zerodrift: w.models.zerodrift[metric], lgbm: w.models.lgbm[metric] }, format: fmt,
        mark: metric === "tpr_at_1fpr" && type === net ? w.dip_week : null, drawn });
    };
    const redraw = Charts.responsive(box, render);
    ZD.toggle($("#drift-metric"), (v) => { metric = v; redraw(); });
    ZD.toggle($("#drift-type"), (v) => { type = v; redraw(); });
    tableButton($("#drift-table-btn"), (on) => { asTable = on; redraw(); });
  }

  // ---------------- how models age ----------------
  function ageing(s) {
    const h = s.horizon, box = $("#age-chart");
    let metric = "tpr_at_1fpr", asTable = false;
    $("#ageing-lede").textContent = `Both models trained on weeks 1-12 and tested on later 12-week blocks. By weeks ${h.worst_block.test_weeks} they raise ${pct(h.worst_block.fpr.zerodrift)} (ZeroDrift) and ${pct(h.worst_block.fpr.lgbm)} (LightGBM) false alarms instead of 1%. Retraining on recent weeks (37-48) brings that back down.`;
    $("#age-worst-label").textContent = `False alarms · weeks ${h.worst_block.test_weeks}`;
    $("#age-worst").textContent = pct(h.worst_block.fpr.zerodrift);
    $("#age-worst-p").textContent = `ZeroDrift trained on weeks 1-12 (LightGBM: ${pct(h.worst_block.fpr.lgbm)}). Both models hold up for about three months, then false alarms jump.`;
    $("#age-retrain-label").textContent = `False alarms · weeks ${h.retrain.test_weeks}`;
    $("#age-retrain").textContent = `${pct(h.retrain.fpr_before.zerodrift)} → ${pct(h.retrain.fpr_after.zerodrift)}`;
    $("#age-retrain-p").textContent = `ZeroDrift trained on weeks 1-12, then on recent weeks 37-48. LightGBM: ${pct(h.retrain.fpr_before.lgbm)} → ${pct(h.retrain.fpr_after.lgbm)}.`;
    const render = (drawn) => {
      const groups = h.old.zerodrift.map((b) => `weeks ${b.test_weeks}`);
      const series = { zerodrift: h.old.zerodrift.map((b) => b[metric]), lgbm: h.old.lgbm.map((b) => b[metric]) };
      if (asTable) return Charts.table(box, ["Test block", "ZeroDrift", "LightGBM"], groups.map((g, i) => [g, pct(series.zerodrift[i], 2), pct(series.lgbm[i], 2)]));
      Charts.bars(box, { groups, series, format: (v, short) => (short ? (100 * v).toFixed(1) : pct(v, 0)), drawn });
    };
    const redraw = Charts.responsive(box, render);
    ZD.toggle($("#age-metric"), (v) => { metric = v; redraw(); });
    tableButton($("#age-table-btn"), (on) => { asTable = on; redraw(); });
  }

  // ---------------- continual learning ----------------
  function continual(s) {
    const c = s.continual, box = $("#ci-chart");
    $("#ba-f-tpr").textContent = pct(c.frozen.tpr_at_1fpr); $("#ba-f-fpr").textContent = pct(c.frozen.fpr);
    $("#ba-u-tpr").textContent = pct(c.updated.tpr_at_1fpr); $("#ba-u-fpr").textContent = pct(c.updated.fpr);
    $("#ba-u-sub").textContent = `About ${Math.round(c.updated.labels / 1000).toLocaleString()},000 labels per run, ${c.updated.seeds} seeds. Weeks 33-64.`;
    $("#callout").textContent = `Most of the false-alarm drop is recalibration. Re-setting the threshold on recent data, with no new weights, already takes false alarms from ${pct(c.frozen.fpr)} to ${pct(c.threshold_only.fpr)}. The model updates add the detection gain: ${pts(c.headline.diff)} pts TPR at 1% FPR (95% CI ${(100 * c.headline.ci_low).toFixed(1)} to ${(100 * c.headline.ci_high).toFixed(1)}, Holm-adjusted p = ${c.headline.p_holm.toFixed(3)}).`;
    $("#ci-foot").textContent = `Source: results/continual_compare.csv. Paired weekly differences vs the frozen run; error bars are 95% CIs. Shuffled-label control: ${pts(c.shuffled.diff)} pts (off axis), so the gains come from real labels.`;
    let asTable = false;
    const render = (drawn) => {
      if (asTable) return Charts.table(box, ["Run", "Gain (pts)", "CI low", "CI high"], c.bars.map((r) => [r.label, pts(r.diff), (100 * r.ci_low).toFixed(1), (100 * r.ci_high).toFixed(1)]));
      Charts.ci(box, { rows: c.bars, headline: "random/0.025/0", drawn });
    };
    const redraw = Charts.responsive(box, render);
    ZD.toggle($("#ci-view"), (v) => { asTable = v === "table"; redraw(); });
  }

  // ---------------- where it fails ----------------
  function fails(s) {
    const VAR = { zerodrift: "var(--series-zd)", lgbm: "var(--lgbm)" };   // CSS tokens, so the theme switch recolours them
    const bars = [];
    for (const [type, t] of Object.entries(s.results)) {
      const v = t.rows.find((r) => r.key === "challenge_detection").values;
      bars.push(el("div", { class: "ft-name", text: typeName(type) }));
      for (const m of ["zerodrift", "lgbm"]) bars.push(el("div", { class: "hbar" }, el("span", { text: Charts.NAMES[m] }),
        el("div", { class: "track" }, el("div", { class: "fill growx", style: `width:${100 * v[m]}%;background:${VAR[m]}` })), el("b", { style: `color:${VAR[m]}`, text: pct(v[m]) })));
    }
    $("#fail-bars").replaceChildren(...bars);
    const ch = s.challenge;
    if (ch) {
      const pick = ch.groups.filter((g) => g.grouping === "av_group" || (g.grouping === "signature" && g.group === "signed"));
      $("#buckets").replaceChildren(el("div", { class: "label", style: "margin-bottom:10px", text: ".NET challenge buckets · from results/error_analysis/" }),
        el("div", { class: "bucket muted" }, el("span", { text: "Bucket (files)" }), el("span", {}, el("span", { class: "long", text: "ZeroDrift" }), el("span", { class: "short", text: "ZD" })), el("span", {}, el("span", { class: "long", text: "LightGBM" }), el("span", { class: "short", text: "LGBM" }))),
        ...pick.map((g) => el("div", { class: "bucket" }, el("span", { text: `${g.group === "signed" ? "digitally signed" : `antivirus today: ${g.group}`} (${g.files})` }),
          el("span", { style: g.detected_zerodrift >= g.detected_lgbm ? "font-weight:700" : "", text: pct(g.detected_zerodrift) }),
          el("span", { style: `color:var(--lgbm);${g.detected_lgbm >= g.detected_zerodrift ? "font-weight:700" : ""}`, text: pct(g.detected_lgbm) }))));
    } else $("#buckets").replaceChildren(el("div", { class: "label", text: "Challenge buckets · run python -m eval.error_analysis" }));
    const d = s.drift_cause;
    $("#cause-label").textContent = `Drift cause · false-alarm jump ${pct(d.baseline_fpr)} → ${pct(d.shock_fpr)}`;
    $("#cause-big").textContent = pct(d.fraction_removed);
    $("#cause-p").textContent = `of the jump disappears when ${d.k === 5 ? "five" : d.k} import columns are neutralised. ${pct(1 - d.fraction_removed)} stays unexplained.`;
    $("#cause-fill").style.width = `${100 * d.fraction_removed}%`;
    $("#cause-meter").setAttribute("aria-label", `${pct(d.fraction_removed)} of the jump explained`);
    $("#cause-small").textContent = `A lead, not a proof: the column group and k were chosen on the same weeks, and it beats ${d.controls_beaten} of ${d.controls} random controls (empirical p = ${d.empirical_p.toFixed(3)}, the smallest ${d.controls} controls allow).`;
    ZD.onView($("#fail-bars"), (instant) => { if (!instant) $$("#fail-bars .fill").forEach((f) => f.animate([{ transform: "scaleX(0)" }, { transform: "none" }], { duration: 800, easing: "cubic-bezier(0.23, 1, 0.32, 1)" })); });
  }

  // ---------------- embedding map ----------------
  function mapSection(s) {
    const box = $("#map-box");
    const io = new IntersectionObserver(async (e) => {
      if (!e[0].isIntersecting) return;
      io.disconnect();
      try {
        const data = await ZD.api("/api/map");
        if (!data) { box.replaceChildren(el("p", { class: "muted", style: "padding:20px", text: "No map yet: run python -m eval.embeddings." })); return; }
        const total = data.train.x.length + data.test.x.length + data.challenge.x.length;
        $("#map-lede").textContent = `A 2D projection of the 128-d embedding: ${data.train.x.length.toLocaleString()} training files, ${data.test.x.length.toLocaleString()} test files and all ${data.challenge.x.length.toLocaleString()} challenge files (${total.toLocaleString()} points). Toggle the colouring, or highlight the challenge malware the model missed.`;
        MapView.create(box, data, { onOpen: (split, row) => { location.href = `/explorer?split=${split}&row=${row}`; } });
      } catch (err) { box.replaceChildren(el("p", { class: "muted", style: "padding:20px", text: `Map unavailable: ${err.message}` })); }
    }, { rootMargin: "600px" });
    io.observe(box);
  }

  function tableButton(btn, onChange) {
    btn.addEventListener("click", () => { const on = btn.getAttribute("aria-pressed") !== "true"; btn.setAttribute("aria-pressed", String(on)); onChange(on); });
  }

  // ---------------- tabs and pill follow the section in view ----------------
  function spy() {
    const pill = $(".pill"), rest = () => pill.classList.toggle("rest", window.scrollY < 120);
    rest(); window.addEventListener("scroll", rest, { passive: true });
    const groups = { top: "top", problem: "top", results: "results", drift: "drift", ageing: "drift", continual: "continual", map: "map", fails: "map", team: "team" };
    const tabs = $$(".tabs [data-spy]"), links = $$(".pill [data-spy]"), bar = $(".tabs .bar");
    const setActive = (id) => {
      tabs.forEach((t) => { const on = t.dataset.spy === id; t.classList.toggle("active", on); if (on) { t.setAttribute("aria-current", "true"); bar.style.width = `${t.offsetWidth}px`; bar.style.transform = `translateX(${t.offsetLeft}px)`; const list = t.parentElement; list.scrollTo({ left: t.offsetLeft - (list.clientWidth - t.offsetWidth) / 2, behavior: reduced.matches ? "auto" : "smooth" }); } else t.removeAttribute("aria-current"); });
      links.forEach((l) => l.classList.toggle("active", l.dataset.spy === id));
    };
    const io = new IntersectionObserver((entries) => entries.forEach((e) => { if (e.isIntersecting) setActive(groups[e.target.id]); }), { rootMargin: "-45% 0px -54% 0px" });
    Object.keys(groups).forEach((id) => { const n = document.getElementById(id); if (n) io.observe(n); });
    setActive("top");
    window.addEventListener("resize", () => { const a = $(".tabs a.active"); if (a) { bar.style.width = `${a.offsetWidth}px`; bar.style.transform = `translateX(${a.offsetLeft}px)`; } });
  }
})();
