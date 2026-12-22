"use client";
// The Explorer: real test and challenge files with the ZeroDrift checkpoint's verdict, their 8 nearest training files,
// LightGBM's score and a what-if slider. The site is static, so these come from public/data/explorer.json, written by
// scripts/build_site_data.py with the same code as the live demo (python -m app.web.server).
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ExplorerData, FileResult, MapData, WhatIf } from "@/lib/data";
import { createMap, type MapView } from "@/lib/map";
import { THEME_EVENT, reducedMotion } from "@/lib/dom";
import { asset, BASE, p2, pct, prob, shortSha } from "@/lib/format";
import { loadMap } from "./MapSection";

const KIND_LABELS: [string, string][] = [["any file", "Any"], ["malware", "Malware"], ["clean files", "Clean"], ["caught malware", "Caught malware"], ["missed malware", "Missed malware"], ["false alarms", "False alarms"]];
const OUT: Record<string, string> = { missed: "Missed", caught: "Caught", "false alarm": "False alarm", correct: "Clean" };
const DOT: Record<string, string> = { missed: "var(--danger)", caught: "var(--series-zd)", "false alarm": "var(--danger)", correct: "var(--grey-bar)" };
const BADGE: Record<string, string> = { missed: "Missed malware", caught: "Caught malware", "false alarm": "False alarm", correct: "Clean, left alone" };
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const sliderToFpr = (v: number) => 0.001 * Math.pow(100, v / 100);   // 0.1% .. 10%, 1% in the middle

/** A file the saved set does not hold (opened from the map): what the map knows about it. */
type Shown = FileResult & { partial?: boolean };

export default function Explorer() {
  const [data, setData] = useState<ExplorerData | null>(null);
  const [mapData, setMapData] = useState<MapData | null | undefined>(undefined);   // undefined while loading, null if it failed
  const [error, setError] = useState("");
  const [kind, setKind] = useState("any file");
  const [seed, setSeed] = useState(0);
  const [current, setCurrent] = useState<Shown | null>(null);
  const [slider, setSlider] = useState(50);
  const [query, setQuery] = useState("");
  const [found, setFound] = useState<FileResult[] | null>(null);
  const [searchNote, setSearchNote] = useState("");
  const detail = useRef<HTMLElement>(null), miniCanvas = useRef<HTMLCanvasElement>(null), miniTip = useRef<HTMLDivElement>(null);
  const mini = useRef<MapView | null>(null);

  useEffect(() => {
    fetch(asset("/data/explorer.json")).then((r) => { if (!r.ok) throw new Error(`explorer.json: ${r.status}`); return r.json(); })
      .then(setData).catch((e) => setError(String(e.message || e)));
  }, []);
  useEffect(() => {   // the map (0.9 MB) loads once the first file is on screen and the browser is idle
    if (!data) return;
    const go = () => loadMap().then(setMapData).catch(() => setMapData(null));
    const idle = (window as Window & { requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number }).requestIdleCallback;
    if (idle) idle(go, { timeout: 2500 }); else window.setTimeout(go, 800);
  }, [data]);

  // map points by "split:row", for files outside the saved set
  const mapIndex = useMemo(() => {
    const idx = new Map<string, { x: number; y: number; label: number; logit: number; family: string | null; week: number }>();
    if (!mapData) return idx;
    for (const split of ["test", "challenge"] as const) {
      const part = mapData[split];
      part.row.forEach((row, i) => idx.set(`${split}:${row}`, { x: part.x[i], y: part.y[i], label: part.label[i], logit: part.logit[i], family: part.family[i], week: part.week[i] }));
    }
    return idx;
  }, [mapData]);

  const lookup = useCallback((split: string, row: number): Shown | null => {
    if (!data) return null;
    const key = `${split}:${row}`;
    if (data.files[key]) return data.files[key];
    const p = mapIndex.get(key);
    if (!p) return null;
    const flagged = p.logit > data.info.threshold_logit, truth = p.label as 0 | 1;
    return { split: split as FileResult["split"], row, sha256: "", family: p.family, week: p.week, truth, probability: sigmoid(p.logit), logit: p.logit,
      flagged, outcome: truth ? (flagged ? "caught" : "missed") : (flagged ? "false alarm" : "correct"),
      neighbours: [], malware_neighbours: 0, position: [p.x, p.y], partial: true };
  }, [data, mapIndex]);

  const open = useCallback((f: Shown | null, fromList = false) => {
    if (!f) return;
    setCurrent(f);
    history.replaceState(null, "", `${BASE}/explorer/?split=${f.split}&row=${f.row}`);
    if (fromList && window.innerWidth < 1100) detail.current?.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
  }, []);

  // start with a real file loaded: the one in the URL, else the first of the list
  const started = useRef(false);
  useEffect(() => {
    if (!data || started.current) return;
    const q = new URLSearchParams(window.location.search), split = q.get("split"), row = q.get("row");
    const fromUrl = split && row !== null ? lookup(split, Number(row)) : null;
    if (fromUrl || !(split && row !== null) || mapData !== undefined) {   // wait for the map when the URL names a file outside the saved set
      started.current = true;
      open(fromUrl ?? data.files[data.lists["any file"][0][0]]);
    }
  }, [data, mapData, lookup, open]);

  const list = useMemo(() => {
    if (!data) return [];
    const seeds = data.lists[kind];
    return seeds[seed % seeds.length].map((k) => data.files[k]).filter(Boolean);
  }, [data, kind, seed]);

  // mini map: centred on the open file with its 8 nearest training files numbered
  useEffect(() => {
    if (!mapData || !miniCanvas.current) return;
    const v = createMap(mapData, { canvas: miniCanvas.current, tip: miniTip.current, compact: true, onOpen: (split, row) => open(lookup(split, row)) });
    mini.current = v;
    const theme = () => v.draw();
    window.addEventListener(THEME_EVENT, theme);
    return () => { window.removeEventListener(THEME_EVENT, theme); v.destroy(); mini.current = null; };
  }, [mapData, lookup, open]);
  useEffect(() => {
    if (!current || !mini.current) return;
    mini.current.setFocus(current.position, (current.neighbour_positions ?? []).map(([x, y]) => ({ x, y })));
  }, [current, mapData]);

  // keys: M miss, C catch, F false alarm, R random (from the saved files)
  useEffect(() => {
    if (!data) return;
    const key = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.ctrlKey || e.metaKey || e.altKey || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName) || t.isContentEditable) return;
      const want = ({ m: "missed", c: "caught", f: "false alarm", r: "" } as Record<string, string>)[e.key.toLowerCase()];
      if (want === undefined) return;
      e.preventDefault();
      const pool = Object.values(data.files).filter((f) => (want ? f.outcome === want && f.split === (want === "false alarm" ? "test" : "challenge") : f.split === "challenge"));
      if (pool.length) open(pool[Math.floor(Math.random() * pool.length)]);
    };
    document.addEventListener("keydown", key);
    return () => document.removeEventListener("keydown", key);
  }, [data, open]);

  const whatif: WhatIf | null = useMemo(() => {
    if (!data) return null;
    const fpr = sliderToFpr(slider);
    return data.whatif.reduce((best, w) => (Math.abs(Math.log(w.fpr / fpr)) < Math.abs(Math.log(best.fpr / fpr)) ? w : best));
  }, [data, slider]);

  const search = (e: React.FormEvent) => {
    e.preventDefault();
    if (!data) return;
    const q = query.trim().toLowerCase();
    if (q.length < 3) { setFound([]); setSearchNote("Type at least 3 characters."); return; }
    const hits = Object.values(data.files).filter((f) => (q.length >= 4 && f.sha256.startsWith(q)) || (f.family ?? "").toLowerCase() === q).slice(0, 20);
    setFound(hits);
    setSearchNote(hits.length ? "" : "Nothing found among the files saved for this site.");
  };

  if (error) return (
    <section className="card detail" style={{ marginTop: 40 }}>
      <h2 className="d-name mono">Could not load the files</h2>
      <p className="d-decision">{`${error}. Run python -m scripts.build_site_data, then rebuild the site.`}</p>
    </section>
  );

  const f = current, thr = data?.info.threshold ?? 0.85, thrLogit = data?.info.threshold_logit;
  const thrText = `(logit ${thrLogit !== undefined ? thrLogit.toFixed(2) : "–"}, P = ${thr.toFixed(2)})`;
  const bad = f && (f.outcome === "missed" || f.outcome === "false alarm");
  const lines: Record<string, [string, string]> = {
    missed: ["Missed: the model said clean.", ` Score is below the threshold ${thrText}, so the model let this malware through.`],
    caught: ["Caught.", ` Score is above the threshold ${thrText}, so the model flags this malware.`],
    "false alarm": ["False alarm.", ` A clean file scored above the threshold ${thrText}, so the model flags it.`],
    correct: ["Correctly left alone.", ` A clean file scored below the threshold ${thrText}.`],
  };
  let note = "";
  if (f && !f.partial) {
    const n = f.neighbours.length, mal = f.malware_neighbours;
    note = `${mal === 0 ? `All ${n} most similar training files are clean` : mal === n ? `All ${n} most similar training files are malware` : `${mal} of its ${n} most similar training files are malware`}. P(malware) ${prob(f.probability)}.`;
    if (f.antivirus) note += ` No antivirus caught it when first scanned; today ${f.antivirus.detected} of ${f.antivirus.engines} engines do.${f.antivirus.signed ? " It is digitally signed." : ""}`;
  } else if (f) {
    note = "This file is on the map but not in the set saved for this site, so its neighbours and LightGBM score are only in the live demo (python -m app.web.server).";
  }

  return (
    <>
      <div className="x-grid">
        <section className="card samples" aria-labelledby="samples-title">
          <div className="label" id="samples-title">Samples</div>
          <div className="chips" role="group" aria-label="Kind of file">
            {KIND_LABELS.map(([k, text]) => <button key={k} type="button" className="chip" aria-pressed={kind === k} onClick={() => { setKind(k); setSeed(0); }}>{text}</button>)}
          </div>
          <ul className="sample-list" aria-label="Files">
            {!data && <li className="muted" style={{ padding: 16 }}>Loading the files…</li>}
            {data && !list.length && <li className="muted" style={{ padding: 16 }}>No files of this kind.</li>}
            {list.map((s) => (
              <li key={`${s.split}:${s.row}`}>
                <button type="button" className="sample" aria-current={!!f && f.split === s.split && f.row === s.row} onClick={() => open(s, true)}>
                  <span className="dot" style={{ background: DOT[s.outcome] }} aria-hidden="true" />
                  <span><span className="nm">{shortSha(s.sha256)}</span><span className="sub">{`${s.split} · wk ${s.week}${s.family ? ` · ${s.family}` : ""}`}</span></span>
                  <span className={`badge ${s.outcome.replace(" ", "-")}`}>{OUT[s.outcome]}</span>
                  <span className="p">{p2(s.probability)}</span>
                </button>
              </li>
            ))}
          </ul>
          <div className="list-foot"><button type="button" className="chip" onClick={() => setSeed(seed + 1)}>Show other files</button>
            <span className="kbd-hint muted">Keys: M miss · C catch · F false alarm · R random</span></div>
        </section>

        <div className="x-right">
          <section className="card detail" ref={detail} aria-live="polite" aria-labelledby="d-name">
            <div className="d-head">
              <h2 className="d-name mono" id="d-name">{f ? (f.sha256 ? shortSha(f.sha256) : `${f.split} #${f.row}`) : "Loading a file…"}</h2>
              {f && <span className={`badge ${f.outcome.replace(" ", "-")}`}>{BADGE[f.outcome]}</span>}
            </div>
            <div className="d-score">
              <div><div className="label">P(malware) = sigmoid(logit)</div>
                <div className="d-prob" style={{ color: bad ? "var(--danger)" : f?.outcome === "caught" ? "var(--accent)" : "var(--text)" }}>{f ? p2(f.probability) : "–"}</div></div>
              <div><div className="label">Decision vs 1%-FPR threshold</div>
                <p className="d-decision">{f && <><b style={bad ? { color: "var(--danger)" } : undefined}>{lines[f.outcome][0]}</b>{lines[f.outcome][1]}</>}</p></div>
            </div>
            <div className="d-bar" role="img" aria-label={f ? `Score ${prob(f.probability)} against the threshold ${pct(thr)}` : "Score bar"}>
              <span className="fill" style={{ width: `${f ? Math.max(0.6, 100 * f.probability) : 0}%`, background: bad ? "var(--danger)" : f?.flagged ? "var(--accent)" : "var(--grey-bar)" }} />
              <span className="thr" style={{ left: `${100 * thr}%` }} />
            </div>
            <div className="d-scale"><span>0</span><span>{`threshold ${thr.toFixed(2)} ▲`}</span></div>
            <div className="facts4">
              {([["Truth", f ? (f.truth ? "malware" : "clean") : "–"], ["Family", f?.family || "none"], ["Week", f?.week ?? "–"], ["Split", f?.split ?? "–"]] as [string, string | number][]).map(([k, v]) => (
                <div key={k}><span className="label">{k}</span><b>{v}</b></div>
              ))}
            </div>
            <p className="d-note">{note}</p>
          </section>
          <div className="x-pair">
            <section className="card" aria-labelledby="mini-title">
              <div className="label" id="mini-title">Where it sits · 8 nearest</div>
              <div className="inner map-box mini">
                <canvas ref={miniCanvas} role="img" aria-label="Map around this file; the neighbour list has the same files as text" />
                <div className="zoom">
                  <button type="button" aria-label="Zoom in" onClick={() => mini.current?.zoomBy(1.5)}>+</button>
                  <button type="button" aria-label="Zoom out" onClick={() => mini.current?.zoomBy(1 / 1.5)}>−</button>
                  <button type="button" aria-label="Back to this file" onClick={() => mini.current?.reset()}>⟲</button>
                </div>
                <div className="tip" ref={miniTip} hidden />
              </div>
              <p className="foot">The star is this file; numbers mark its 8 nearest training files in the 128-d embedding, drawn where they sit on the UMAP map.</p>
            </section>
            <section className="card" aria-labelledby="nb-title">
              <div className="label" id="nb-title">Neighbours (128-d, cosine)</div>
              <ol className="neighbours">
                {f?.neighbours.map((nb, i) => (
                  <li key={i}><span>train · <span className={nb.label === "malware" ? "mal" : "cln"}>{nb.label === "malware" ? "malware" : "clean"}</span>{nb.family !== "-" ? ` · ${nb.family}` : ""}{` · wk ${nb.week}`}</span>
                    <span className="s">{`sim ${nb.similarity.toFixed(4)}`}</span></li>
                ))}
              </ol>
              {f?.partial && <p className="foot">Only in the live demo for this file.</p>}
            </section>
          </div>
        </div>
      </div>

      <div className="x-tools">
        <section className="card" aria-labelledby="both-title">
          <div className="label" id="both-title">Both models on this file</div>
          {f && <BothModels f={f} />}
        </section>
        <section className="card" aria-labelledby="wi-title">
          <label className="label" id="wi-title" htmlFor="whatif">What if we allow more false alarms?</label>
          <input id="whatif" type="range" min={0} max={100} step={1} value={slider} onChange={(e) => setSlider(+e.target.value)}
            aria-describedby="wi-out" aria-valuetext={whatif ? `${pct(whatif.fpr)} false alarms allowed` : undefined} />
          <div className="wi-row"><span>False alarms allowed: <b>{whatif ? pct(whatif.fpr) : "1%"}</b></span><span>Challenge caught: <b>{whatif ? pct(whatif.challenge_detection) : "–"}</b></span></div>
          <p className="foot" id="wi-out">{whatif && `Threshold P = ${whatif.threshold.toFixed(2)}. Test weeks: ${pct(whatif.test_tpr)} of malware caught, ${pct(whatif.test_fpr, 2)} of clean files flagged.${f ? (f.logit > whatif.threshold_logit ? " This file would be flagged." : " This file would not be flagged.") : ""}`}</p>
        </section>
        <section className="card" aria-labelledby="find-title">
          <label className="label" id="find-title" htmlFor="search">Find a file</label>
          <form className="search" role="search" onSubmit={search}>
            <input id="search" placeholder="sha256 start or family, e.g. heracles" autoComplete="off" value={query} onChange={(e) => setQuery(e.target.value)} />
            <button className="btn" type="submit">Search</button>
          </form>
          <ul className="found" aria-live="polite">
            {searchNote && <li className="muted" style={{ padding: "8px 0" }}>{searchNote}</li>}
            {found?.map((r) => (
              <li key={`${r.split}:${r.row}`}><button type="button" onClick={() => open(r, true)}>{`${r.split} · ${r.truth ? "malware" : "clean"} · ${r.family || "no family"} · ${r.sha256.slice(0, 12)}`}</button></li>
            ))}
          </ul>
          <p className="foot">{`Searches the ${data ? Object.keys(data.files).length : "–"} files saved for this site. Scoring your own EMBER2024 feature record needs the live model: python -m app.web.server.`}</p>
        </section>
      </div>
    </>
  );
}

function BothModels({ f }: { f: Shown }) {
  const card = (name: string, p: number, flagged: boolean, lead: boolean) => {
    const res = f.truth === 1 ? (flagged ? "caught" : "missed") : (flagged ? "false alarm" : "correct");
    const good = res === "caught" || res === "correct";
    return (
      <div key={name} className={lead ? "lead" : ""}>
        <span className="label">{name}</span>
        <div className="num" style={name === "LightGBM" && lead ? { fontWeight: 700, color: "var(--lgbm)" } : undefined}>{prob(p)}</div>
        <div className="res" style={{ color: good ? "var(--accent)" : "var(--danger)" }}>{res}</div>
      </div>
    );
  };
  if (!f.lgbm) return <div className="both">{card("ZeroDrift", f.probability, f.flagged, false)}<div className="muted">{f.partial ? "LightGBM's score for this file is in the live demo." : "No LightGBM score saved."}</div></div>;
  // LightGBM goes first, in bold, when it is right and ZeroDrift is not
  const lgRight = f.lgbm.flagged === (f.truth === 1) && f.flagged !== (f.truth === 1);
  const both = [card("LightGBM", f.lgbm.probability, f.lgbm.flagged, lgRight), card("ZeroDrift", f.probability, f.flagged, false)];
  return <div className="both">{lgRight ? both : both.reverse()}</div>;
}
