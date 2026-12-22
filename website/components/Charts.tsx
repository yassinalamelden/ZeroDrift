"use client";
// The interactive parts of the story page: toggles, the SVG charts with their table views, and the count-up numbers.
import { useEffect, useRef, useState, type ReactNode } from "react";
import { animate } from "motion";
import * as charts from "@/lib/charts";
import { onView, reducedMotion, THEME_EVENT } from "@/lib/dom";
import { pct, pts, typeName } from "@/lib/format";
import type { Block, Diff, ResultRow, Weekly } from "@/lib/data";

/** A group of buttons with aria-pressed, one of which is on. */
export function Toggle<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: [T, string][]; onChange: (v: T) => void }) {
  return (
    <div className="toggle" role="group" aria-label={label}>
      {options.map(([v, text]) => <button key={v} type="button" aria-pressed={v === value} onClick={() => onChange(v)}>{text}</button>)}
    </div>
  );
}

/** Draws with `render(box, drawn)` at the box's width; redraws on resize and theme change, animating only the first time. */
function useChart(render: (box: HTMLDivElement, drawn: boolean) => void, deps: unknown[]) {
  const box = useRef<HTMLDivElement>(null), drawn = useRef(false), width = useRef(0);
  const fn = useRef(render);
  fn.current = render;
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const run = (force: boolean) => {
      if (!el.clientWidth || (!force && el.clientWidth === width.current)) return;
      width.current = el.clientWidth; fn.current(el, drawn.current); drawn.current = true;
    };
    const ro = new ResizeObserver(() => run(false));
    ro.observe(el);
    const theme = () => run(true);
    window.addEventListener(THEME_EVENT, theme);
    return () => { ro.disconnect(); window.removeEventListener(THEME_EVENT, theme); };
  }, []);
  useEffect(() => {   // data or option changes redraw at once
    const el = box.current;
    if (el && drawn.current) fn.current(el, true);
  }, deps);
  return box;
}

function DataTable({ head, rows }: { head: string[]; rows: (string | number)[][] }) {
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead><tr>{head.map((h) => <th key={h} scope="col">{h}</th>)}</tr></thead>
        <tbody>{rows.map((r) => <tr key={String(r[0])}>{r.map((c, i) => (i ? <td key={i}>{c}</td> : <th key={i} scope="row">{c}</th>))}</tr>)}</tbody>
      </table>
    </div>
  );
}

function TableView({ on, setOn, children }: { on: boolean; setOn: (v: boolean) => void; children: ReactNode }) {
  return <div className="tableview"><button type="button" className="chip" aria-pressed={on} onClick={() => setOn(!on)}>Table view</button><span>{children}</span></div>;
}

// ---------------- results table ----------------
export function ResultsTable({ results }: { results: Record<string, { rows: ResultRow[] }> }) {
  const [type, setType] = useState("Dot_Net");
  const fmt = (v: number, f: string) => (f === "dec4" ? v.toFixed(4) : pct(v, 2));
  return (
    <div className="reveal">
      <Toggle label="File type" value={type} options={Object.keys(results).map((t) => [t, typeName(t)])} onChange={setType} />
      <div className="card" style={{ marginTop: 16, padding: "8px 8px 0" }}>
        <div className="table-wrap">
          <table className="results">
            <caption className="sr-only">Test results of ZeroDrift and LightGBM, {typeName(type)}</caption>
            <thead><tr>
              <th scope="col">Metric</th>
              <th scope="col" className="zd"><span className="long">ZeroDrift</span><span className="short">ZD</span></th>
              <th scope="col" className="lg"><span className="long">LightGBM</span><span className="short">LGBM</span></th>
            </tr></thead>
            <tbody>
              {results[type].rows.map((r) => (
                <tr key={r.key}>
                  <td>{r.label}<small>{r.note}</small></td>
                  <td className={`zd${r.winner === "zerodrift" ? " win" : ""}`}>{fmt(r.values.zerodrift, r.format)}</td>
                  <td className={`lg${r.winner === "lgbm" ? " win" : ""}`}>{fmt(r.values.lgbm, r.format)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

// ---------------- drift over time ----------------
const METRIC_NAMES: Record<string, string> = { tpr_at_1fpr: "TPR at 1% FPR", fpr: "False-alarm rate", f1: "F1" };
type Metric = "tpr_at_1fpr" | "fpr" | "f1";

export function DriftChart({ weekly }: { weekly: Record<string, Weekly> }) {
  const [metric, setMetric] = useState<Metric>("tpr_at_1fpr");
  const [type, setType] = useState("Dot_Net");
  const [asTable, setAsTable] = useState(false);
  const w = weekly[type];
  const fmt = metric === "f1" ? (v: number) => v.toFixed(3) : (v: number) => pct(v, metric === "fpr" ? 1 : 0);
  const box = useChart((el, drawn) => charts.line(el, { weeks: w.weeks, series: { zerodrift: w.models.zerodrift[metric], lgbm: w.models.lgbm[metric] }, format: fmt,
    mark: metric === "tpr_at_1fpr" && type === "Dot_Net" ? w.dip_week : null, drawn }), [metric, type, asTable]);
  return (
    <div className="card reveal" style={{ marginTop: 48 }}>
      <div className="card-head">
        <div className="label">{`${METRIC_NAMES[metric]} · weeks ${w.weeks[0]}-${w.weeks[w.weeks.length - 1]} · ${typeName(type)}`}</div>
        <div className="toggles">
          <Toggle label="Metric" value={metric} options={[["tpr_at_1fpr", "TPR@1%"], ["fpr", "FPR"], ["f1", "F1"]]} onChange={setMetric} />
          <Toggle label="File type" value={type} options={Object.keys(weekly).map((t) => [t, typeName(t)])} onChange={setType} />
        </div>
      </div>
      <div className="inner chart" ref={box} hidden={asTable} />
      {asTable && <div className="inner chart"><DataTable head={["Week", "ZeroDrift", "LightGBM"]}
        rows={w.weeks.map((wk, i) => [wk, ...(["zerodrift", "lgbm"] as const).map((m) => (metric === "f1" ? w.models[m][metric][i].toFixed(4) : pct(w.models[m][metric][i], 2)))])} /></div>}
      <p className="foot">Source: results/weekly/. One seed. Toggles switch metric (TPR at 1% FPR / false-alarm rate / F1) and file type (.NET / Win64).</p>
      <TableView on={asTable} setOn={setAsTable}>Weeks as rows, the two models as columns.</TableView>
    </div>
  );
}

// ---------------- how models age ----------------
export function AgeChart({ old }: { old: { zerodrift: Block[]; lgbm: Block[] } }) {
  const [metric, setMetric] = useState<"tpr_at_1fpr" | "fpr">("tpr_at_1fpr");
  const [asTable, setAsTable] = useState(false);
  const groups = old.zerodrift.map((b) => `weeks ${b.test_weeks}`);
  const series = { zerodrift: old.zerodrift.map((b) => b[metric]), lgbm: old.lgbm.map((b) => b[metric]) };
  const box = useChart((el, drawn) => charts.bars(el, { groups, series, format: (v, short) => (short ? (100 * v).toFixed(1) : pct(v, 0)), drawn }), [metric, asTable]);
  return (
    <div className="card reveal">
      <div className="card-head"><div className="label">.NET · trained on weeks 1-12</div>
        <Toggle label="Metric" value={metric} options={[["tpr_at_1fpr", "TPR@1%"], ["fpr", "FPR"]]} onChange={setMetric} /></div>
      <div className="inner chart" ref={box} hidden={asTable} />
      {asTable && <div className="inner chart"><DataTable head={["Test block", "ZeroDrift", "LightGBM"]} rows={groups.map((g, i) => [g, pct(series.zerodrift[i], 2), pct(series.lgbm[i], 2)])} /></div>}
      <p className="foot">Source: results/drift_horizon.csv. One seed. Each group is a 12-week test block.</p>
      <TableView on={asTable} setOn={setAsTable}>The four test blocks as rows, the two models as columns.</TableView>
    </div>
  );
}

// ---------------- continual learning ----------------
export function CiChart({ bars, shuffled }: { bars: (Diff & { run: string; label: string })[]; shuffled: Diff }) {
  const [view, setView] = useState<"bar" | "table">("bar");
  const box = useChart((el, drawn) => charts.ci(el, { rows: bars, headline: "random/0.025/0", drawn }), [view]);
  return (
    <div className="card reveal" style={{ marginTop: 48 }}>
      <div className="card-head"><div className="label">TPR at 1% FPR · gain vs frozen · weeks 33-64 · 95% CI</div>
        <Toggle label="View" value={view} options={[["bar", "Bar"], ["table", "Table"]]} onChange={setView} /></div>
      <div className="inner chart" ref={box} hidden={view === "table"} />
      {view === "table" && <div className="inner chart"><DataTable head={["Run", "Gain (pts)", "CI low", "CI high"]}
        rows={bars.map((r) => [r.label, pts(r.diff), (100 * r.ci_low).toFixed(1), (100 * r.ci_high).toFixed(1)])} /></div>}
      <p className="foot">{`Source: results/continual_compare.csv. Paired weekly differences vs the frozen run; error bars are 95% CIs. Shuffled-label control: ${pts(shuffled.diff)} pts (off axis), so the gains come from real labels.`}</p>
    </div>
  );
}

/** A number that counts up once (900 ms) when it comes into view. The final text is in the HTML, so readers without
 *  JavaScript, screen readers and reduced motion always get the real value; only the digits on screen are tweened. */
export function CountUp({ text, className, id }: { text: string; className?: string; id?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const node = ref.current;
    if (!node || reducedMotion() || !/\d/.test(text)) return;
    let stop = () => {};
    const cancel = onView(node, (instant) => {
      if (instant) return;
      node.setAttribute("aria-label", text);
      const controls = animate(0, 1, { duration: 0.9, ease: [0.23, 1, 0.32, 1],
        onUpdate: (k) => { node.textContent = text.replace(/\d+(?:\.\d+)?/g, (m) => (parseFloat(m) * k).toFixed((m.split(".")[1] || "").length)); },
        onComplete: () => { node.textContent = text; node.removeAttribute("aria-label"); } });
      stop = () => controls.stop();
    });
    return () => { cancel(); stop(); node.textContent = text; };
  }, [text]);
  return <div ref={ref} className={className} id={id}>{text}</div>;
}

/** Bars that grow in once when they come into view (the challenge-detection bars). */
export function GrowIn({ children, className }: { children: ReactNode; className?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    return onView(node, (instant) => {
      if (instant) return;
      node.querySelectorAll<HTMLElement>(".fill").forEach((f) => f.animate([{ transform: "scaleX(0)" }, { transform: "none" }], { duration: 800, easing: "cubic-bezier(0.23, 1, 0.32, 1)" }));
    });
  }, []);
  return <div ref={ref} className={className}>{children}</div>;
}
