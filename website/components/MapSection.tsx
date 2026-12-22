"use client";
// The embedding map on the story page. map.json (about 0.9 MB) loads when the section is near the screen.
import { useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import type { MapData } from "@/lib/data";
import { createMap, toPoints, type Layer, type LegendItem, type MapView, type Point } from "@/lib/map";
import { THEME_EVENT } from "@/lib/dom";
import { asset } from "@/lib/format";
import { Toggle } from "./Charts";

export async function loadMap(): Promise<MapData> {
  const r = await fetch(asset("/data/map.json"));
  if (!r.ok) throw new Error(`map.json: ${r.status}`);
  return r.json();
}

export function Legend({ items }: { items: LegendItem[] }) {
  return <>{items.map((it) => <span key={it.text}><i className={it.ring ? "ring" : ""} style={it.ring ? { borderColor: it.color } : { background: it.color }} />{it.text}</span>)}</>;
}

export default function MapSection() {
  const router = useRouter();
  const box = useRef<HTMLDivElement>(null), canvas = useRef<HTMLCanvasElement>(null), tip = useRef<HTMLDivElement>(null);
  const view = useRef<MapView | null>(null);
  const [data, setData] = useState<MapData | null>(null);
  const [error, setError] = useState("");
  const [layer, setLayer] = useState<Layer>("label");
  const [missed, setMissed] = useState(false);
  const [legend, setLegend] = useState<LegendItem[]>([]);
  const [asTable, setAsTable] = useState(false);

  useEffect(() => {   // load when within 600 px of the screen
    const io = new IntersectionObserver((e) => {
      if (!e[0].isIntersecting) return;
      io.disconnect();
      loadMap().then(setData).catch((err) => setError(String(err.message || err)));
    }, { rootMargin: "600px" });
    if (box.current) io.observe(box.current);
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    if (!data || !canvas.current) return;
    const v = createMap(data, { canvas: canvas.current, tip: tip.current, onOpen: (split, row) => router.push(`/explorer/?split=${split}&row=${row}`) });
    view.current = v;
    setLegend(v.legend());
    const theme = () => { v.draw(); setLegend(v.legend()); };
    window.addEventListener(THEME_EVENT, theme);
    return () => { window.removeEventListener(THEME_EVENT, theme); v.destroy(); view.current = null; };
  }, [data, router]);

  useEffect(() => {
    const v = view.current;
    if (!v) return;
    if (missed) v.setMissed(true); else v.setLayer(layer);
    setLegend(v.legend());
  }, [layer, missed]);

  const counts = data ? { train: data.train.x.length, test: data.test.x.length, challenge: data.challenge.x.length } : null;
  return (
    <>
      <p className="lede reveal">{counts ? lede(counts) : "A 2D projection of the 128-d embedding. Toggle the colouring, or highlight the challenge malware the model missed."}</p>
      <div className="grid-2">
        <div className="card reveal">
          <div className="card-head"><div className="label">UMAP · .NET · ZeroDrift embedding</div>
            <Toggle label="Colour by" value={missed ? ("" as Layer) : layer} options={[["label", "Label"], ["family", "Family"], ["split", "Split"]]}
              onChange={(v) => { setMissed(false); setLayer(v); }} /></div>
          <div className="inner map-box" ref={box}>
            {error ? <p className="muted" style={{ padding: 20 }}>{`Map unavailable: ${error}`}</p> : <>
              <canvas ref={canvas} role="img" aria-label="UMAP map of the ZeroDrift embedding. Use the table view for the same points as text." />
              <div className="zoom">
                <button type="button" aria-label="Zoom in" onClick={() => view.current?.zoomBy(1.5)}>+</button>
                <button type="button" aria-label="Zoom out" onClick={() => view.current?.zoomBy(1 / 1.5)}>−</button>
                <button type="button" aria-label="Reset the view" onClick={() => view.current?.reset()}>⟲</button>
              </div>
              <div className="tip" ref={tip} hidden />
              <span className="note">drag to pan · pinch or + / − to zoom · click a test or challenge dot</span>
            </>}
          </div>
          <p className="foot">Real UMAP coordinates from results/embedding_map/. UMAP keeps neighbours, not distances: only the grouping means something.</p>
          <div className="tableview"><button type="button" className="chip" aria-pressed={asTable} onClick={() => setAsTable(!asTable)}>Table view</button><span>The test and challenge points as a sortable list.</span></div>
          {asTable && data && <PointTable data={data} />}
        </div>
        <aside className="card legend-card reveal" aria-label="Map legend">
          <div className="label">Legend</div>
          <div className="items"><Legend items={legend} /></div>
          <div className="label">Highlight</div>
          <button type="button" className="chip" aria-pressed={missed} style={{ marginTop: 14 }} onClick={() => setMissed(!missed)}>Missed challenge files</button>
          <p>Challenge set: malware that no antivirus caught when first scanned. Missed means the model scored it below the 1%-FPR threshold.</p>
        </aside>
      </div>
    </>
  );
}

function lede(c: { train: number; test: number; challenge: number }) {
  const n = (x: number) => x.toLocaleString("en");
  return `A 2D projection of the 128-d embedding: ${n(c.train)} training files, ${n(c.test)} test files and all ${n(c.challenge)} challenge files (${n(c.train + c.test + c.challenge)} points). Toggle the colouring, or highlight the challenge malware the model missed.`;
}

function PointTable({ data }: { data: MapData }) {
  const rows = useMemo(() => toPoints(data).filter((p) => p.split !== "train"), [data]);
  const [key, setKey] = useState<keyof Point>("logit");
  const [dir, setDir] = useState(1);
  const [page, setPage] = useState(0);
  const per = 50;
  const sorted = useMemo(() => rows.slice().sort((a, b) => {
    const x = a[key] ?? "", y = b[key] ?? "";
    return x > y ? dir : x < y ? -dir : 0;
  }), [rows, key, dir]);
  const pages = Math.ceil(sorted.length / per);
  const th = (k: keyof Point, t: string) => (
    <th scope="col"><button type="button" className="chip" style={{ minHeight: 32 }} aria-label={`Sort by ${t}`}
      onClick={() => { setDir(key === k ? -dir : 1); setKey(k); setPage(0); }}>{t + (key === k ? (dir > 0 ? " ↑" : " ↓") : "")}</button></th>
  );
  return (
    <div>
      <div className="table-wrap" style={{ marginTop: 14 }}>
        <table className="data-table">
          <thead><tr>{th("split", "Split")}{th("outcome", "Outcome")}{th("family", "Family")}{th("week", "Week")}{th("logit", "Logit")}</tr></thead>
          <tbody>{sorted.slice(page * per, page * per + per).map((p) => (
            <tr key={`${p.split}:${p.row}`}>
              <th scope="row"><a href={asset(`/explorer/?split=${p.split}&row=${p.row}`)}>{`${p.split} #${p.row}`}</a></th>
              <td>{p.outcome}</td><td>{p.family || "–"}</td><td>{p.week}</td><td>{p.logit.toFixed(2)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <div className="pager">
        <button type="button" className="chip" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
        {`Page ${page + 1} of ${pages} · ${rows.length.toLocaleString("en")} test and challenge points`}
        <button type="button" className="chip" disabled={page >= pages - 1} onClick={() => setPage(page + 1)}>Next</button>
      </div>
    </div>
  );
}
