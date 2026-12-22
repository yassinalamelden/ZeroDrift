// The Explorer: real test and challenge files, scored live by the ZeroDrift checkpoint through the FastAPI server.
"use strict";

(async () => {
  const { el, $, $$, pct, prob, p2, shortSha, api, toast, reduced } = ZD;
  ZD.menu();
  const state = { kind: "any file", seed: 0, current: null, list: [], map: null };
  const OUT = { missed: "Missed", caught: "Caught", "false alarm": "False alarm", correct: "Clean", scored: "Scored" };
  const DOT = { missed: "var(--danger)", caught: "var(--series-zd)", "false alarm": "var(--danger)", correct: "var(--grey-bar)", scored: "var(--grey-bar)" };

  // Error state: the detail card says what failed instead of staying on "Loading".
  const fail = (what, e) => {
    $("#d-name").textContent = what;
    $("#d-decision").textContent = `${e.message}. Check that the server is running (python -m app.web.server) and reload the page.`;
    $("#sample-list").replaceChildren();
  };
  let info;
  try { info = await api("/api/info"); } catch (e) { fail("Could not reach the model", e); return; }
  const thr = info.threshold;

  // The map loads in the background; the file shows first.
  const mapReady = api("/api/map").then((data) => {
    if (!data) { $("#mini").replaceChildren(el("p", { class: "muted", style: "padding:16px", text: "No map yet: run python -m eval.embeddings." })); return null; }
    state.map = MapView.create($("#mini"), data, { compact: true, onOpen: (split, row) => open(split, row) });
    return state.map;
  }).catch(() => null);

  // ---------- sample list ----------
  async function loadList(openFirst) {
    state.list = await api(`/api/samples?kind=${encodeURIComponent(state.kind)}&seed=${state.seed}`);
    renderList();
    if (openFirst && state.list.length) await open(state.list[0].split, state.list[0].row);
  }
  function renderList() {
    const cur = state.current;
    $("#sample-list").replaceChildren(...state.list.map((f) => el("li", {}, el("button", {
      class: "sample", "aria-current": String(!!cur && cur.split === f.split && cur.row === f.row),
      onclick: () => open(f.split, f.row, true),
    }, el("span", { class: "dot", style: `background:${DOT[f.outcome]}`, "aria-hidden": "true" }),
      el("span", {}, el("span", { class: "nm", text: shortSha(f.sha256) }), el("span", { class: "sub", text: `${f.split} · wk ${f.week}${f.family ? ` · ${f.family}` : ""}` })),
      el("span", { class: `badge ${f.outcome.replace(" ", "-")}`, text: OUT[f.outcome] }),
      el("span", { class: "p", text: p2(f.probability) })))));
    if (!state.list.length) $("#sample-list").append(el("li", { class: "muted", style: "padding:16px", text: "No files of this kind." }));
  }
  $$("#kinds .chip").forEach((b) => b.addEventListener("click", async () => {
    $$("#kinds .chip").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    state.kind = b.dataset.kind; state.seed = 0;
    await loadList(false);
  }));
  $("#shuffle").addEventListener("click", async () => { state.seed += 1; await loadList(false); });

  // ---------- one file ----------
  async function open(split, row, fromList) {
    try { show(await api(`/api/file/${split}/${row}`), fromList); } catch (e) { toast(e.message); }
  }
  function show(f, fromList) {
    state.current = f;
    if (f.split) history.replaceState(null, "", `/explorer?split=${f.split}&row=${f.row}`);
    renderList();
    const malware = f.truth === 1, p = f.probability;
    const badge = { missed: "Missed malware", caught: "Caught malware", "false alarm": "False alarm", correct: "Clean, left alone", scored: f.flagged ? "Flagged" : "Not flagged" }[f.outcome];
    $("#d-name").textContent = f.split ? shortSha(f.sha256) : "pasted record";
    $("#d-badge").className = `badge ${f.outcome.replace(" ", "-")}`; $("#d-badge").textContent = badge;
    const bad = f.outcome === "missed" || f.outcome === "false alarm";
    $("#d-prob").textContent = p2(p);
    $("#d-prob").style.color = bad ? "var(--danger)" : f.outcome === "caught" ? "var(--accent)" : "var(--text)";
    const thrText = `(logit ${info.threshold_logit !== undefined ? info.threshold_logit.toFixed(2) : ""}${info.threshold_logit !== undefined ? ", " : ""}P = ${thr.toFixed(2)})`;
    const lines = {
      missed: [`Missed: the model said clean.`, ` Score is below the threshold ${thrText}, so the model let this malware through.`],
      caught: [`Caught.`, ` Score is above the threshold ${thrText}, so the model flags this malware.`],
      "false alarm": [`False alarm.`, ` A clean file scored above the threshold ${thrText}, so the model flags it.`],
      correct: [`Correctly left alone.`, ` A clean file scored below the threshold ${thrText}.`],
      scored: [f.flagged ? "Flagged." : "Not flagged.", ` Score is ${f.flagged ? "above" : "below"} the threshold ${thrText}. The record's true label is unknown.`],
    }[f.outcome];
    $("#d-decision").replaceChildren(el("b", { style: bad ? "color:var(--danger)" : "", text: lines[0] }), lines[1]);
    $("#d-fill").style.width = `${Math.max(0.6, 100 * p)}%`;
    $("#d-fill").style.background = bad ? "var(--danger)" : f.flagged ? "var(--accent)" : "var(--grey-bar)";
    $("#d-thr").style.left = `${100 * thr}%`;
    $("#d-thr-label").textContent = `threshold ${thr.toFixed(2)} ▲`;
    $("#d-bar").setAttribute("aria-label", `Score ${prob(p)} against the threshold ${pct(thr)}`);
    const facts = [["Truth", f.truth === null ? "unknown" : malware ? "malware" : "clean"], ["Family", f.family || "none"], ["Week", f.week ?? "–"], ["Split", f.split || "pasted"]];
    $("#d-facts").replaceChildren(...facts.map(([k, v]) => el("div", {}, el("span", { class: "label", text: k }), el("b", { text: v }))));
    const n = f.neighbours.length, mal = f.malware_neighbours;
    let note = `${mal === 0 ? `All ${n} most similar training files are clean` : mal === n ? `All ${n} most similar training files are malware` : `${mal} of its ${n} most similar training files are malware`}. P(malware) ${prob(p)}.`;
    if (f.antivirus) note += ` No antivirus caught it when first scanned; today ${f.antivirus.detected} of ${f.antivirus.engines} engines do.${f.antivirus.signed ? " It is digitally signed." : ""}`;
    if (f.file_type && f.file_type !== info.file_type) note += ` This model was trained on ${ZD.typeName(info.file_type)} files only.`;
    $("#d-note").textContent = note;

    $("#neighbours").replaceChildren(...f.neighbours.map((nb) => el("li", {},
      el("span", {}, "train · ", el("span", { class: nb.label === "malware" ? "mal" : "cln", text: nb.label === "malware" ? "malware" : "clean" }), nb.family !== "-" ? ` · ${nb.family}` : "", ` · wk ${nb.week}`),
      el("span", { class: "s", text: `sim ${nb.similarity.toFixed(4)}` }))));
    renderBoth(f);
    updateWhatif();
    mapReady.then((m) => {
      if (!m) return;
      const neighbours = (f.neighbour_positions || []).map(([x, y]) => ({ x, y }));
      m.setFocus(f.position, neighbours);
    });
    if (fromList && window.innerWidth < 1100) $("#detail").scrollIntoView({ behavior: reduced.matches ? "auto" : "smooth", block: "start" });
  }

  function renderBoth(f) {
    const card = (name, p, flagged, lead) => {
      const res = f.truth === 1 ? (flagged ? "caught" : "missed") : f.truth === 0 ? (flagged ? "false alarm" : "correct") : (flagged ? "flagged" : "not flagged");
      const good = res === "caught" || res === "correct";
      return el("div", { class: lead ? "lead" : "" }, el("span", { class: "label", text: name }), el("div", { class: "num", style: name === "LightGBM" && lead ? "font-weight:700;color:var(--lgbm)" : "", text: prob(p) }),
        el("div", { class: "res", style: `color:${good ? "var(--accent)" : res.includes("flag") ? "var(--text)" : "var(--danger)"}`, text: res }));
    };
    if (!f.lgbm) { $("#both").replaceChildren(card("ZeroDrift", f.probability, f.flagged, false), el("div", { class: "muted", text: f.split ? "Run python -m train.train_lgbm to compare." : "Only ZeroDrift scores pasted records." })); return; }
    const lgRight = f.truth !== null && (f.lgbm.flagged === (f.truth === 1)) && (f.flagged !== (f.truth === 1));
    const both = [card("LightGBM", f.lgbm.probability, f.lgbm.flagged, lgRight), card("ZeroDrift", f.probability, f.flagged, false)];
    $("#both").replaceChildren(...(lgRight ? both : both.reverse()));
  }

  // ---------- what if ----------
  const sliderToFpr = (v) => 0.001 * Math.pow(100, v / 100);   // 0.1% .. 10%, 1% in the middle
  let wiTimer;
  $("#whatif").addEventListener("input", () => { clearTimeout(wiTimer); wiTimer = setTimeout(updateWhatif, 120); });
  async function updateWhatif() {
    const fpr = sliderToFpr(+$("#whatif").value), f = state.current;
    const where = f && f.split ? `&split=${f.split}&row=${f.row}` : "";
    const w = await api(`/api/whatif?fpr=${fpr}${where}`);
    $("#wi-fpr").textContent = pct(w.fpr); $("#wi-ch").textContent = pct(w.challenge_detection);
    $("#whatif").setAttribute("aria-valuetext", `${pct(w.fpr)} false alarms allowed`);
    let text = `Threshold P = ${w.threshold.toFixed(2)}. Test weeks: ${pct(w.test_tpr)} of malware caught, ${pct(w.test_fpr, 2)} of clean files flagged.`;
    if ("file_flagged" in w) text += w.file_flagged ? " This file would be flagged." : " This file would not be flagged.";
    $("#wi-out").textContent = text;
  }

  // ---------- search, paste, keys ----------
  $("#search-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("#search").value.trim();
    if (q.length < 3) { $("#found").replaceChildren(el("li", { class: "muted", style: "padding:8px 0", text: "Type at least 3 characters." })); return; }
    const found = await api(`/api/search?q=${encodeURIComponent(q)}`);
    $("#found").replaceChildren(...(found.length ? found.map((r) => el("li", {}, el("button", { onclick: () => open(r.split, r.row, true) },
      `${r.split} · ${r.label ? "malware" : "clean"} · ${r.family || "no family"} · ${r.sha256.slice(0, 12)}`)))
      : [el("li", { class: "muted", style: "padding:8px 0", text: "Nothing found." })]));
  });
  $("#record-go").addEventListener("click", async () => {
    try { show(await api("/api/record", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: $("#record").value }) }), true); }
    catch (e) { toast(e.message); }
  });
  document.addEventListener("keydown", async (e) => {
    const t = e.target;
    if (e.ctrlKey || e.metaKey || e.altKey || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName) || t.isContentEditable) return;
    const kind = { m: "missed malware", c: "caught malware", f: "false alarms", r: "any file" }[e.key.toLowerCase()];
    if (!kind) return;
    e.preventDefault();
    try { show(await api(`/api/random?split=${kind === "false alarms" ? "test" : "challenge"}&kind=${encodeURIComponent(kind)}`)); } catch (err) { toast(err.message); }
  });

  // ---------- start with a real file loaded ----------
  const q = new URLSearchParams(location.search);
  if (q.get("split") && q.get("row") !== null) { await loadList(false); await open(q.get("split"), +q.get("row")); }
  else await loadList(true).catch((e) => fail("Could not load the sample files", e));
})();
