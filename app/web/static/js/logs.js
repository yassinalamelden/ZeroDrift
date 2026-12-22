// The /logs page (issue #15): upload network logs, then read the cards, devices, timeline and events.
// Everything from a log is written as text (textContent through ZD.el), never as HTML.
"use strict";

(() => {
  const { el, $, api, toast, css } = ZD;
  const PAGE = 100;
  const state = { id: null, info: null, filters: {}, offset: 0, total: 0, rows: [], selected: null, timeline: null, hover: null, files: [] };

  // ---- formats
  const iso = (ts) => new Date(ts * 1000).toISOString().replace("T", " ");
  const when = (ts) => (ts == null ? "–" : ts > 1e9 ? iso(ts).slice(11, 23) : `+${ts.toFixed(3)} s`);
  const whenFull = (ts) => (ts == null ? "–" : ts > 1e9 ? `${iso(ts).slice(0, 23)} UTC` : `${ts.toFixed(6)} s from the capture start`);
  const span = (s) => (s >= 120 ? `${(s / 60).toFixed(1)} min` : s >= 1 ? `${s.toFixed(1)} s` : `${(s * 1000).toFixed(0)} ms`);
  const num = (n) => Number(n || 0).toLocaleString("en-US");
  const bytes = (b) => (b == null ? "–" : b < 1024 ? `${b} B` : b < 1048576 ? `${(b / 1024).toFixed(1)} KB` : `${(b / 1048576).toFixed(1)} MB`);
  const pc = (p) => (p < 0.001 ? "<0.1%" : p > 0.999 ? ">99.9%" : `${(100 * p).toFixed(1)}%`);
  const FORMATS = { "zeek-tsv": "Zeek TSV", "zeek-json": "Zeek JSON", "wireshark-csv": "Wireshark CSV", "router-syslog": "router syslog" };

  // ---- upload
  function setWarnings(list, error) {
    const box = $("#warnings");
    box.replaceChildren(...list.map((w) => el("li", { class: error ? "err" : undefined, text: w })));
  }

  async function send(files) {
    if (!files.length) return;
    const fd = new FormData();
    for (const f of files) fd.append("files", f, f.name);
    await open(() => api("/api/logs", { method: "POST", body: fd }), `Reading ${files.length} file${files.length > 1 ? "s" : ""}…`);
  }

  async function open(request, busy) {
    setWarnings([busy]);
    try {
      if (state.id) await api(`/api/logs/${state.id}`, { method: "DELETE" }).catch(() => {});
      const info = await request();
      state.id = info.id;
      state.info = info;
      state.filters = {};
      state.offset = 0;
      state.selected = null;
      setWarnings(info.warnings);
      $("#loaded").hidden = false;
      $("#loaded-text").textContent = `${info.sample ? "Sample: " : ""}${info.files.join(", ")} · ${info.formats.map((f) => FORMATS[f] || f).join(" + ")} · `
        + `${num(info.events)} events · ${num(info.devices)} device${info.devices === 1 ? "" : "s"} · ${span(info.end - info.start)}`;
      fillSelect($("#f-protocol"), "All protocols", info.protocols, info.counts && info.counts.protocol, info.events);
      fillSelect($("#f-type"), "All event types", info.event_types, info.counts && info.counts.event_type, info.events);
      $("#view").hidden = false;
      const [summary, timeline, files] = await Promise.all([api(`/api/logs/${state.id}/summary`), api(`/api/logs/${state.id}/timeline`),
        info.logs.files ? api(`/api/logs/${state.id}/files`) : Promise.resolve(null)]);
      state.files = files ? files.files : [];
      renderFiles(files);
      renderCards(summary.cards);
      renderDevices(summary);
      state.timeline = timeline;
      drawTimeline();
      renderDetail(null);
      await loadEvents();
    } catch (e) {
      setWarnings([e.message], true);
    }
  }

  async function forget() {
    if (!state.id) return;
    await api(`/api/logs/${state.id}`, { method: "DELETE" }).catch(() => {});
    state.id = null;
    $("#view").hidden = true;
    $("#loaded").hidden = true;
    $("#file").value = "";
    setWarnings([]);
    toast("Upload forgotten: the server no longer holds it.");
  }

  function fillSelect(select, all, values, counts, total) {
    const n = (v) => (counts && counts[v] != null ? num(counts[v]) : undefined);
    select.replaceChildren(el("option", { value: "", text: all, "data-count": total != null ? num(total) : undefined }),
      ...values.map((v) => el("option", { value: v, text: v, "data-count": n(v) })));
  }


  async function loadSamples() {
    const select = $("#sample");
    try {
      const list = await api("/api/logs/samples");
      const wanted = new URLSearchParams(location.search).get("sample");  // /logs?sample=<name> opens a sample directly
      if (wanted && list.some((s) => s.name === wanted)) open(() => api(`/api/logs/samples/${encodeURIComponent(wanted)}`, { method: "POST" }), `Loading the ${wanted} sample…`);
      select.replaceChildren(el("option", { value: "", text: list.length ? "Load a sample…" : "No samples yet" }),
        ...list.map((s) => el("option", { value: s.name, "data-note": s.note || undefined, text: s.name })));
      $("#sample-go").disabled = !list.length;
      if (!list.length) $("#sample-go").title = "Make them with: python scripts/make_sample_logs.py";
    } catch (e) {
      $("#sample-go").disabled = true;
    }
  }

  // ---- live router feed (only when the server runs with --syslog)
  const ago = (t) => { const s = Math.max(0, Date.now() / 1000 - t); return s < 90 ? `${Math.round(s)} s ago` : `${Math.round(s / 60)} min ago`; };
  async function liveStatus() {
    let st;
    try { st = await api("/api/logs/live/status"); } catch (e) { return; }
    $("#live").hidden = !st.enabled;
    if (!st.enabled) return;
    $("#live-status").textContent = `· UDP ${st.port} · ${num(st.accepted)} messages from the router${st.last ? `, last ${ago(st.last)}` : ", none yet"}`
      + (st.other_sender ? ` · ${num(st.other_sender)} from other senders ignored` : "");
    document.querySelector(".lg-dot").classList.toggle("idle", !st.last || Date.now() / 1000 - st.last > 60);
  }
  const openLive = () => open(() => api("/api/logs/live", { method: "POST" }), "Reading the router feed…");

  // ---- summary cards
  function renderCards(all) {
    // cards that need another kind of log are listed in one line instead of taking a column each
    const cards = all.filter((c) => c.applies), off = all.filter((c) => !c.applies);
    $("#cards-off").textContent = off.length ? `Not in this upload: ${off.map((c) => `${c.title} (${c.note.charAt(0).toLowerCase()}${c.note.slice(1).replace(/\.$/, "")})`).join(" · ")}.` : "";
    $("#cards-off").hidden = !off.length;
    $("#cards").replaceChildren(...cards.map((c) => {
      const flagged = c.key !== "talkers" && c.value > 0;
      const rows = (c.rows || []).map((r) => el("li", {},
        el("button", { type: "button", title: `Show ${r.device} in the table`, onclick: () => setFilter({ device: r.device }), text: r.device }),
        el("span", { text: c.key === "talkers" ? `${num(r.events)} ev · ${bytes(r.bytes)}`
          : c.key === "bursts" ? `${num(r.count)} at ${when(r.start)}` : num(r.count) })));
      return el("section", { class: `card lg-card${flagged ? " alert" : ""}${c.applies ? "" : " off"}`, "aria-label": c.title },
        el("div", { class: "label", text: c.title }),
        el("div", { class: "num" }, c.applies ? num(c.value) : "n/a", el("small", { text: c.applies ? c.unit : "" })),
        rows.length ? el("ol", {}, rows) : null,
        el("p", { class: "foot", text: c.note }));
    }));
  }

  // ---- devices (Kismet-style list: alerts first)
  function renderDevices(summary) {
    $("#dev-count").textContent = summary.device_total > summary.device_list.length
      ? `${num(summary.device_list.length)} of ${num(summary.device_total)}` : `${num(summary.device_total)}`;
    $("#devices").replaceChildren(...summary.device_list.map((d) => el("li", {},
      el("button", { class: "lg-dev", type: "button", "data-device": d.device, "aria-pressed": "false", onclick: () => setFilter({ device: state.filters.device === d.device ? undefined : d.device }) },
        el("span", { class: "nm", text: d.device }),
        el("span", { class: `al${d.alerts ? " on" : ""}`, text: d.alerts ? `${num(d.alerts)} alert${d.alerts > 1 ? "s" : ""}` : "no alerts" }),
        el("span", { class: "sub", text: `${num(d.events)} events · ${bytes(d.bytes)} · ${(d.protocols || []).join(", ")}` })))));
    syncDevices();
  }
  function syncDevices() {
    document.querySelectorAll(".lg-dev").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.device === state.filters.device)));
  }

  // ---- timeline: one lane per device, one cell per time slot; brightness = events, red tick = an alert
  const LANE = 24, AXIS = 26;
  function layout() {
    const t = state.timeline, canvas = $("#timeline");
    const w = canvas.parentElement.clientWidth;
    const label = Math.min(130, Math.round(w * 0.3));
    return { t, canvas, w, label, h: t.lanes.length * LANE + AXIS, cell: (w - label - 12) / (t.lanes[0] ? t.lanes[0].counts.length : 1) };
  }
  function drawTimeline() {
    const t = state.timeline;
    if (!t) return;
    const { canvas, w, h, label, cell } = layout();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.height = `${h}px`;
    const g = canvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    if (!t.lanes.length) {
      g.fillStyle = css("--muted");
      g.font = `12px ${css("--mono")}`;
      g.fillText("No device events to draw.", 12, 20);
      return;
    }
    const max = Math.max(1, ...t.lanes.flatMap((l) => l.counts));
    const accent = css("--accent"), danger = css("--danger"), muted = css("--muted"), line = css("--line"), text = css("--text");
    g.font = `11px ${css("--mono")}`;
    g.textBaseline = "middle";
    t.lanes.forEach((lane, i) => {
      const y = i * LANE;
      const chosen = lane.device === state.filters.device;
      g.fillStyle = chosen ? accent : lane.device === "other devices" ? muted : text;
      g.fillText(lane.device, 10, y + LANE / 2, label - 16);
      g.fillStyle = line;
      g.fillRect(label, y + LANE - 1, w - label - 12, 1);
      lane.counts.forEach((c, j) => {
        if (!c) return;
        const x = label + j * cell;
        g.globalAlpha = 0.18 + 0.82 * Math.sqrt(c / max);
        g.fillStyle = accent;
        g.fillRect(x + 1, y + 4, Math.max(1, cell - 2), LANE - 9);
        g.globalAlpha = 1;
        if (lane.alerts[j]) { g.fillStyle = danger; g.fillRect(x + 1, y + 2, Math.max(2, cell - 2), 3); }
      });
      if (state.hover && state.hover.lane === i) {
        g.strokeStyle = text;
        g.lineWidth = 1;
        g.strokeRect(label + state.hover.bucket * cell + 0.5, y + 1.5, cell - 1, LANE - 4);
      }
    });
    // files from files.log: a dot in their device's lane, red = flagged by ZeroDrift, white = not flagged, grey = unknown
    const laneOf = new Map(t.lanes.map((l, i) => [l.device, i])), other = laneOf.get("other devices");
    const n = t.lanes[0].counts.length, surface = css("--bg");
    for (const f of state.files) {
      const i = laneOf.has(f.device) ? laneOf.get(f.device) : other;
      if (i === undefined || f.ts == null) continue;
      const j = Math.min(n - 1, Math.max(0, Math.floor((f.ts - t.start) / t.bucket_s)));
      const x = label + (j + 0.5) * cell, y = i * LANE + LANE / 2;
      g.beginPath(); g.arc(x, y, 5, 0, 2 * Math.PI);
      g.fillStyle = f.status === "flagged" ? danger : f.status === "not flagged" ? text : muted;
      g.fill(); g.lineWidth = 2; g.strokeStyle = surface; g.stroke();
    }
    g.fillStyle = muted;
    g.textBaseline = "alphabetic";
    const yAxis = t.lanes.length * LANE + 18;
    g.textAlign = "left"; g.fillText(when(t.start), label, yAxis);
    g.textAlign = "right"; g.fillText(when(t.end), w - 12, yAxis);
    if (w - label > 380) { g.textAlign = "center"; g.fillText(`slot = ${span(t.bucket_s)}`, label + (w - label - 12) / 2, yAxis); }
    g.textAlign = "left";
  }
  function hit(e) {
    if (!state.timeline || !state.timeline.lanes.length) return null;
    const { canvas, label, cell, t } = layout();
    const r = canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    const lane = Math.floor(y / LANE), bucket = Math.floor((x - label) / cell);
    if (lane < 0 || lane >= t.lanes.length || bucket < 0 || bucket >= t.lanes[0].counts.length) return null;
    return { lane, bucket, x, y };
  }
  function hover(e) {
    const h = hit(e), tip = $("#tl-tip");
    state.hover = h;
    drawTimeline();
    if (!h) { tip.hidden = true; return; }
    const t = state.timeline, lane = t.lanes[h.lane], a = t.start + h.bucket * t.bucket_s;
    tip.replaceChildren(el("b", { text: lane.device }), el("br"),
      el("span", { class: "t", text: `${when(a)} – ${when(a + t.bucket_s)}` }), el("br"),
      `${num(lane.counts[h.bucket])} events`, lane.alerts[h.bucket] ? el("span", { text: ` · ${num(lane.alerts[h.bucket])} alerts` }) : "");
    tip.hidden = false;
    const box = $("#tl-box").clientWidth;
    tip.style.left = `${Math.min(h.x + 14, box - 250)}px`;
    tip.style.top = `${h.y + 14}px`;
  }
  function pick(e) {
    const h = hit(e);
    if (!h) return;
    const t = state.timeline, lane = t.lanes[h.lane], a = t.start + h.bucket * t.bucket_s;
    setFilter({ device: lane.device === "other devices" ? undefined : lane.device, start: a, end: a + t.bucket_s });
  }

  // ---- events table + filters
  function setFilter(change) {
    Object.assign(state.filters, change);
    for (const k of Object.keys(state.filters)) if (state.filters[k] === undefined || state.filters[k] === "" || state.filters[k] === false) delete state.filters[k];
    state.offset = 0;
    syncDevices();
    drawTimeline();
    loadEvents();
  }
  function readForm() {
    setFilter({ protocol: $("#f-protocol").value || undefined, event_type: $("#f-type").value || undefined,
                alert: $("#f-alert").checked || undefined, q: $("#f-q").value.trim() || undefined });
  }
  function clearFilters() {
    $("#f-protocol").value = ""; $("#f-type").value = ""; $("#f-alert").checked = false; $("#f-q").value = "";
    state.filters = {};
    setFilter({});
  }
  function renderActive() {
    const f = state.filters, chips = [];
    const chip = (text, keys) => el("button", { class: "chip", type: "button", title: "Remove this filter",
      onclick: () => setFilter(Object.fromEntries(keys.map((k) => [k, undefined]))), text: `${text} ×` });
    if (f.device) chips.push(chip(f.device, ["device"]));
    if (f.start != null) chips.push(chip(`${when(f.start)} – ${when(f.end)}`, ["start", "end"]));
    if (f.conn) chips.push(chip(`uid ${f.conn}`, ["conn"]));
    $("#active").replaceChildren(...chips);
  }

  async function loadEvents() {
    if (!state.id) return;
    renderActive();
    const params = new URLSearchParams({ offset: state.offset, limit: PAGE });
    for (const [k, v] of Object.entries(state.filters)) params.set(k, v);
    try {
      const page = await api(`/api/logs/${state.id}/events?${params}`);
      state.total = page.total;
      state.rows = page.rows;
      renderRows();
    } catch (e) {
      setWarnings([e.message], true);
    }
  }

  function renderRows() {
    const body = $("#rows");
    if (!state.rows.length) {
      body.replaceChildren(el("tr", { class: "empty" }, el("td", { colspan: "6", text: "No events match these filters." })));
    } else {
      body.replaceChildren(...state.rows.map((r) => {
        const tr = el("tr", { tabindex: "0", class: r.alert ? "lg-alert" : undefined, "aria-selected": String(state.selected === r.id) },
          el("td", { class: "t", text: when(r.ts) }),
          el("td", { class: "n", text: r.device || "–" }),
          el("td", { class: "n c-peer", text: r.peer || "–" }),
          el("td", { class: "c-proto", text: r.protocol || "–" }),
          el("td", {}, r.event_type || "–", r.alert ? el("span", { class: "badge missed", text: r.alert }) : null),
          el("td", { class: "d", text: r.detail || "" }));
        const choose = () => { state.selected = r.id; renderRows(); renderDetail(r); };
        tr.addEventListener("click", choose);
        tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); choose(); } });
        return tr;
      }));
    }
    const a = state.total ? state.offset + 1 : 0, b = Math.min(state.offset + PAGE, state.total);
    $("#page").textContent = `${num(a)}–${num(b)} of ${num(state.total)}`;
    $("#ev-count").textContent = `${num(state.total)} match`;
    $("#prev").disabled = state.offset === 0;
    $("#next").disabled = b >= state.total;
  }

  // ---- files: ZeroDrift's verdict for each file whose SHA-256 is in the EMBER2024 test or challenge set
  const STATUS = { flagged: ["flagged", "missed"], "not flagged": ["not flagged", "correct"], unknown: ["unknown", "scored"], "no hash": ["no hash", "scored"] };
  function knowing(v) {
    if (!v) return "";
    const truth = v.truth === 1 ? "malware" : "clean";
    const what = { caught: "the model is right", missed: "the model missed it", "false alarm": "a false alarm", correct: "the model is right" }[v.outcome];
    return `${v.split} file · week ${v.week}${v.family ? ` · ${v.family}` : ""} · truly ${truth}: ${what}`;
  }
  function renderFiles(res) {
    const box = $("#files");
    box.hidden = !res || !res.total;
    if (box.hidden) return;
    const c = res.counts;
    $("#files-count").textContent = `${num(res.total)} files · ${num(c.flagged)} flagged · ${num(c["not flagged"])} not flagged · ${num(c.unknown)} unknown`
      + (c["no hash"] ? ` · ${num(c["no hash"])} without SHA-256` : "");
    $("#files-note").textContent = res.available
      ? "Only the SHA-256 is compared with the EMBER2024 test and challenge sets; no file is downloaded. A hash that is not there is unknown: to score such a file, paste its EMBER2024 feature record in the Explorer."
      : "This server has no model loaded, so files cannot be checked.";
    $("#file-rows").replaceChildren(...res.files.map((f) => {
      const v = f.verdict, [badge, cls] = STATUS[f.status];
      const link = v ? el("a", { href: `/explorer?split=${encodeURIComponent(v.split)}&row=${encodeURIComponent(v.row)}`, text: "Open in Explorer" })
        : f.status === "unknown" ? el("a", { href: "/explorer", text: "Paste its record" }) : "–";
      const tr = el("tr", { class: f.status === "flagged" ? "lg-alert" : undefined },
        el("td", { class: "t", text: when(f.ts) }),
        el("td", { class: "n", text: f.device || "–" }),
        el("td", { class: "d", text: f.detail || "" }),
        el("td", {}, el("span", { class: `badge ${cls}`, text: badge }), v ? el("span", { class: "lg-p", text: ` P ${pc(v.probability)}` }) : null,
          v && v.lgbm ? el("div", { class: "lg-p", text: `LightGBM: ${v.lgbm.flagged ? "flagged" : "not flagged"}` }) : null),
        el("td", { class: "d", text: v ? knowing(v) : f.status === "unknown" ? "not in the test or challenge set" : "files.log has no SHA-256 for it" }),
        el("td", {}, link));
      return tr;
    }));
  }

  // ---- detail pane (Zui-style: the records that share the Zeek connection id)
  async function renderDetail(r) {
    $("#dt-empty").hidden = !!r;
    $("#dt-related").hidden = true;
    if (!r) { $("#dt-fields").replaceChildren(); return; }
    const fields = [["Time", whenFull(r.ts)], ["Device", r.device], ["Peer", r.peer], ["Log", r.log], ["Protocol", r.protocol],
      ["Event", r.event_type], ["Detail", r.detail], ["Bytes", r.bytes == null ? null : bytes(r.bytes)], ["Alert", r.alert],
      ["Zeek uid", r.uid], ["SHA-256", r.sha256]];
    if (r.score != null) {
      const thr = state.info.model_threshold;
      const over = thr != null && r.score > thr;
      fields.push(["Wi-Fi model", `score ${r.score.toFixed(3)} (1 − P(normal))${thr == null ? "" : over
        ? ` · over the threshold ${thr.toFixed(3)}: flagged as ${r.predicted}` : ` · under the threshold ${thr.toFixed(3)}: looks normal`}`]);
    }
    if (r.label) fields.push(["Dataset label", r.label]);
    const file = r.log === "files" ? state.files.find((f) => f.id === r.id) : null;
    if (file) {
      const v = file.verdict;
      fields.push(["ZeroDrift", v ? `${v.flagged ? "flagged" : "not flagged"} · P(malware) ${pc(v.probability)} · threshold ${pc(v.threshold)}`
        : file.status === "unknown" ? "unknown: not in the EMBER2024 test or challenge set" : "no SHA-256, cannot be checked"]);
      if (v && v.lgbm) fields.push(["LightGBM", `${v.lgbm.flagged ? "flagged" : "not flagged"} · P(malware) ${pc(v.lgbm.probability)}`]);
      if (v) fields.push(["Dataset", knowing(v)]);
    }
    $("#dt-fields").replaceChildren(...fields.filter(([, v]) => v != null && v !== "").flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: String(v) })]));
    if (!r.uid) return;
    try {
      const page = await api(`/api/logs/${state.id}/events?${new URLSearchParams({ conn: r.uid, limit: 50 })}`);
      const others = page.rows.filter((x) => x.id !== r.id);
      if (state.selected !== r.id) return;
      $("#related").replaceChildren(...(others.length ? others.map((x) => el("li", {}, el("b", { text: `${x.log} · ${x.event_type}` }), ` ${when(x.ts)} · ${x.detail || ""}`))
        : [el("li", { class: "muted", text: "No other record in this upload shares this connection id." })]),
        el("li", {}, el("button", { class: "chip", type: "button", onclick: () => setFilter({ conn: r.uid, device: undefined, start: undefined, end: undefined }), text: "Show them in the table" })));
      $("#dt-related").hidden = false;
    } catch (e) { /* the upload may have expired; the table shows the error on its next load */ }
  }

  // ---- wiring
  function init() {
    ZD.menu();
    ["#sample", "#f-protocol", "#f-type"].forEach((s) => ZD.select($(s)));
    loadSamples();
    const drop = $("#drop");
    $("#file").addEventListener("change", (e) => send([...e.target.files]));
    ["dragenter", "dragover"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => send([...e.dataTransfer.files]));
    $("#sample-go").addEventListener("click", () => {
      const name = $("#sample").value || ($("#sample").options[1] && $("#sample").options[1].value);
      if (name) open(() => api(`/api/logs/samples/${encodeURIComponent(name)}`, { method: "POST" }), `Loading the ${name} sample…`);
    });
    $("#forget").addEventListener("click", forget);
    $("#live-go").addEventListener("click", openLive);
    liveStatus().then(() => { if (!$("#live").hidden && new URLSearchParams(location.search).has("live")) openLive(); });  // /logs?live=1
    setInterval(() => {
      if (!$("#live").hidden) liveStatus();
      if ($("#live-auto").checked && state.info && state.info.live && !document.hidden) openLive();
    }, 10000);
    $("#filters").addEventListener("submit", (e) => { e.preventDefault(); readForm(); });
    ["#f-protocol", "#f-type", "#f-alert"].forEach((s) => $(s).addEventListener("change", readForm));
    $("#f-clear").addEventListener("click", clearFilters);
    $("#prev").addEventListener("click", () => { state.offset = Math.max(0, state.offset - PAGE); loadEvents(); });
    $("#next").addEventListener("click", () => { state.offset += PAGE; loadEvents(); });
    const canvas = $("#timeline");
    canvas.addEventListener("mousemove", hover);
    canvas.addEventListener("mouseleave", () => { state.hover = null; $("#tl-tip").hidden = true; drawTimeline(); });
    canvas.addEventListener("click", pick);
    window.addEventListener("zd-theme", drawTimeline);
    if ("ResizeObserver" in window) new ResizeObserver(() => drawTimeline()).observe($("#tl-box"));
  }
  init();
})();
