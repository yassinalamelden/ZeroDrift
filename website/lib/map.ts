// The UMAP map of the embedding, drawn on a canvas (about 22,000 real points from results/embedding_map/).
// Drag to pan, pinch or the +/- buttons to zoom, hover for a file's facts, click a test or challenge dot to open it.
import type { MapData, MapPart } from "./data";
import { cssVar, el, isLight } from "./dom";
import { prob } from "./format";

export type Layer = "label" | "family" | "split";
export interface Point { x: number; y: number; split: "train" | "test" | "challenge"; row: number; label: number; family: string | null; week: number; logit: number; group: number; outcome: string }
export interface LegendItem { color: string; text: string; ring?: boolean }

// Two palettes, one per theme; the light one is darker so points stay visible on paper.
const DARK = { clean: "rgba(126,154,148,.55)", caught: "#5eff88", missed: "#ff5c5c", train: "rgba(126,154,148,.35)", test: "rgba(200,255,217,.75)",
  challenge: "#5eff88", dim: "rgba(126,154,148,.16)", star: "#f2a65a", label: "#e6f2ef", outline: "#061217", neighbour: "#ffffff",
  family: ["#5eff88", "#f2a65a", "#7cc4ff", "#ff8fb1", "#ffd166", "#b69cff", "#56e0d0", "#ff5c5c"] };
const LIGHT = { clean: "rgba(83,107,102,.45)", caught: "#12a150", missed: "#d32f2f", train: "rgba(83,107,102,.3)", test: "rgba(10,125,56,.75)",
  challenge: "#c46a00", dim: "rgba(83,107,102,.13)", star: "#c46a00", label: "#0b191b", outline: "#ffffff", neighbour: "#0b191b",
  family: ["#12a150", "#c46a00", "#1f77d0", "#d6336c", "#8a6d00", "#6f4bd8", "#0f8f80", "#c62828"] };
type Palette = typeof DARK;

export function toPoints(data: MapData): Point[] {
  const out: Point[] = [], thr = data.threshold;
  const add = (part: MapPart, split: Point["split"]) => part.x.forEach((x, i) => {
    const label = part.label[i], flagged = part.flagged ? part.flagged[i] : part.logit[i] > thr;
    out.push({ x, y: part.y[i], split, row: part.row[i], label, family: part.family[i], week: part.week[i], logit: part.logit[i], group: part.group ? part.group[i] : -1,
      outcome: label ? (flagged ? "caught" : "missed") : (flagged ? "false alarm" : "clean") });
  });
  add(data.train, "train"); add(data.test, "test"); add(data.challenge, "challenge");
  return out;
}

export interface MapView {
  draw(): void;
  setLayer(layer: Layer): void;
  setMissed(on: boolean): void;
  legend(): LegendItem[];
  zoomBy(f: number): void;
  reset(): void;
  setFocus(position: [number, number] | undefined, neighbours: { x: number; y: number }[], zoom?: number): void;
  destroy(): void;
}

interface Opts { canvas: HTMLCanvasElement; tip: HTMLElement | null; onOpen?: (split: string, row: number) => void; compact?: boolean }

export function createMap(data: MapData, { canvas, tip, onOpen, compact }: Opts): MapView {
  const ctx = canvas.getContext("2d")!;
  const pts = toPoints(data), thrP = 1 / (1 + Math.exp(-data.threshold));
  let xs0 = Infinity, xs1 = -Infinity, ys0 = Infinity, ys1 = -Infinity;
  for (const p of pts) { xs0 = Math.min(xs0, p.x); xs1 = Math.max(xs1, p.x); ys0 = Math.min(ys0, p.y); ys1 = Math.max(ys1, p.y); }
  const bounds = { x0: xs0, x1: xs1, y0: ys0, y1: ys1 };
  const state = { layer: "label" as Layer, missed: false, zoom: 1, cx: (bounds.x0 + bounds.x1) / 2, cy: (bounds.y0 + bounds.y1) / 2,
    focus: null as null | { x: number; y: number; neighbours: { x: number; y: number }[] }, focusZoom: 1, screen: [] as [number, number, Point][] };
  const col = (): Palette => (isLight() ? LIGHT : DARK);

  const scale = () => Math.min(canvas.clientWidth / (bounds.x1 - bounds.x0), canvas.clientHeight / (bounds.y1 - bounds.y0)) * 0.9 * state.zoom;
  const toScreen = (x: number, y: number): [number, number] => {
    const s = scale();
    return [canvas.clientWidth / 2 + (x - state.cx) * s, canvas.clientHeight / 2 - (y - state.cy) * s];
  };
  function colour(p: Point, C: Palette) {
    if (state.missed) return p.split === "challenge" && p.outcome === "missed" ? C.missed : C.dim;
    if (state.layer === "family") return p.split === "train" && p.group >= 0 ? C.family[p.group] : C.dim;
    if (state.layer === "split") return C[p.split];
    if (p.split === "train") return p.label ? C.caught : C.clean;
    return p.outcome === "caught" ? C.caught : p.outcome === "clean" ? C.clean : C.missed;
  }
  function draw() {
    const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight, C = col();
    const mono = cssVar("--font-jetbrains") || "monospace";   // canvas text cannot read CSS variables, so resolve the font here
    if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    state.screen = [];
    const r = compact ? 1.4 : 1.7;
    // training first, then test, then challenge on top; missed files and false alarms as rings
    for (const pass of ["train", "test", "challenge"]) {
      for (const p of pts) {
        if (p.split !== pass) continue;
        const [sx, sy] = toScreen(p.x, p.y);
        if (sx < -4 || sy < -4 || sx > w + 4 || sy > h + 4) continue;
        const c = colour(p, C), ring = pass !== "train" && (p.outcome === "missed" || p.outcome === "false alarm") && c !== C.dim;
        ctx.beginPath();
        ctx.arc(sx, sy, pass === "train" ? r : ring ? 3.2 : 2.4, 0, Math.PI * 2);
        if (ring) { ctx.strokeStyle = c; ctx.lineWidth = 1.5; ctx.stroke(); } else { ctx.fillStyle = c; ctx.fill(); }
        if (pass !== "train" || !compact) state.screen.push([sx, sy, p]);
      }
    }
    if (state.focus) {
      const f = state.focus;
      f.neighbours.forEach((n, i) => {
        const [x, y] = toScreen(n.x, n.y);
        ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fillStyle = C.neighbour; ctx.fill();
        ctx.fillStyle = C.label; ctx.font = `11px ${mono}`; ctx.fillText(String(i + 1), x + 7, y - 6);
      });
      const [x, y] = toScreen(f.x, f.y);
      ctx.beginPath();
      for (let k = 0; k < 10; k++) { const rr = k % 2 ? 5 : 12, a = -Math.PI / 2 + (k * Math.PI) / 5; ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); }
      ctx.closePath(); ctx.fillStyle = C.star; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = C.outline; ctx.stroke();
      ctx.fillStyle = C.star; ctx.font = `12px ${mono}`; ctx.fillText("this file", x + 14, y + 16);
    }
  }
  function nearest(mx: number, my: number, max = 10) {
    let best: Point | null = null, bd = max * max;
    for (const [sx, sy, p] of state.screen) { const d = (sx - mx) ** 2 + (sy - my) ** 2; if (d < bd) { bd = d; best = p; } }
    return best;
  }
  function showTip(p: Point | null, mx: number, my: number) {
    if (!tip) return;
    if (!p) { tip.hidden = true; return; }
    const head = p.split === "train" ? `training · ${p.label ? "malware" : "clean"} · week ${p.week}` : `${p.outcome} · ${p.split} · week ${p.week}`;
    const bad = p.outcome === "missed" || p.outcome === "false alarm";
    tip.replaceChildren(el("div", { style: `color:${bad && p.split !== "train" ? "var(--danger)" : "var(--accent)"};text-transform:uppercase;letter-spacing:.06em`, text: head }),
      el("div", { text: `logit ${p.logit.toFixed(2)} · P(malware) ${prob(1 / (1 + Math.exp(-p.logit)))}` }),
      el("div", { class: "t", text: `${p.family ? `family ${p.family} · ` : ""}threshold ${data.threshold.toFixed(2)} (P ${thrP.toFixed(2)})` }),
      ...(p.split !== "train" && onOpen ? [el("div", { class: "t", text: "click to open in the Explorer" })] : []));
    tip.style.left = `${Math.max(8, Math.min(mx + 14, canvas.clientWidth - 296))}px`;
    tip.style.top = `${Math.max(8, Math.min(my + 14, canvas.clientHeight - 110))}px`;
    tip.hidden = false;
  }

  // ---- pointer: drag to pan, two fingers to pinch ----
  const active = new Map<number, [number, number]>();
  let moved = false, pinch: null | { d: number; zoom: number } = null;
  const zoomBy = (f: number) => { state.zoom = Math.min(40, Math.max(0.6, state.zoom * f)); draw(); };
  const down = (e: PointerEvent) => {
    canvas.setPointerCapture(e.pointerId); active.set(e.pointerId, [e.clientX, e.clientY]); moved = false;
    if (active.size === 2) { const [a, b] = [...active.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), zoom: state.zoom }; }
  };
  const move = (e: PointerEvent) => {
    const rect = canvas.getBoundingClientRect(), mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const prev = active.get(e.pointerId);
    if (prev) {
      active.set(e.pointerId, [e.clientX, e.clientY]);
      if (active.size === 2 && pinch) {
        const [a, b] = [...active.values()];
        state.zoom = Math.min(40, Math.max(0.6, (pinch.zoom * Math.hypot(a[0] - b[0], a[1] - b[1])) / pinch.d)); moved = true; draw(); return;
      }
      const dx = e.clientX - prev[0], dy = e.clientY - prev[1];
      if (Math.abs(dx) + Math.abs(dy) > 1) { moved = true; canvas.classList.add("drag"); const s = scale(); state.cx -= dx / s; state.cy += dy / s; draw(); }
      return;
    }
    showTip(nearest(mx, my), mx, my);
  };
  const end = (e: PointerEvent) => {
    const wasMoved = moved;
    active.delete(e.pointerId); if (active.size < 2) pinch = null; canvas.classList.remove("drag");
    if (e.type === "pointerup" && !wasMoved && onOpen) {
      const rect = canvas.getBoundingClientRect(), p = nearest(e.clientX - rect.left, e.clientY - rect.top, 14);
      if (p && p.split !== "train") onOpen(p.split, p.row);
      else if (p) showTip(p, e.clientX - rect.left, e.clientY - rect.top);
    }
  };
  const leave = () => { if (tip) tip.hidden = true; };
  const wheel = (e: WheelEvent) => {   // ctrl/cmd + wheel (and trackpad pinch) zooms; a plain wheel scrolls the page
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault(); zoomBy(e.deltaY < 0 ? 1.15 : 1 / 1.15);
  };
  canvas.addEventListener("pointerdown", down);
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  canvas.addEventListener("pointerleave", leave);
  canvas.addEventListener("wheel", wheel, { passive: false });
  const ro = new ResizeObserver(() => draw());
  ro.observe(canvas);

  const center = (x: number, y: number, z: number) => { state.cx = x; state.cy = y; state.zoom = z; };
  draw();
  return {
    draw,
    setLayer(layer) { state.layer = layer; state.missed = false; draw(); },
    setMissed(on) { state.missed = on; draw(); },
    legend() {
      const C = col();
      if (state.missed) return [{ color: C.missed, text: "Challenge malware, missed", ring: true }, { color: C.dim, text: "Every other file" }];
      if (state.layer === "family") return [...data.families.map((f, i) => ({ color: C.family[i], text: f })), { color: C.dim, text: "Other files" }];
      if (state.layer === "split") return [{ color: C.train, text: "Training sample" }, { color: C.test, text: "Test sample" }, { color: C.challenge, text: "Challenge set" }];
      return [{ color: C.clean, text: "Clean" }, { color: C.caught, text: "Malware, caught" }, { color: C.missed, text: "Malware missed, or false alarm", ring: true }];
    },
    zoomBy,
    reset() {
      if (state.focus) center(state.focus.x, state.focus.y, state.focusZoom);
      else center((bounds.x0 + bounds.x1) / 2, (bounds.y0 + bounds.y1) / 2, 1);
      draw();
    },
    setFocus(position, neighbours, zoom = 3.2) {
      if (!position) { state.focus = null; draw(); return; }
      state.focus = { x: position[0], y: position[1], neighbours };
      state.focusZoom = zoom; center(position[0], position[1], zoom); draw();
    },
    destroy() {
      ro.disconnect();
      canvas.removeEventListener("pointerdown", down); canvas.removeEventListener("pointermove", move);
      canvas.removeEventListener("pointerup", end); canvas.removeEventListener("pointercancel", end);
      canvas.removeEventListener("pointerleave", leave); canvas.removeEventListener("wheel", wheel);
    },
  };
}
