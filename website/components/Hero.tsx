"use client";
// The hero: skyline photo, a pixel band, a scan line that sweeps the photo, boxes on real challenge files (with both
// models' verdicts), and the console rail that types out the real weekly results.
import { Fragment, useEffect, useRef, useState } from "react";
import Link from "next/link";
import type { HeroFile, Weekly } from "@/lib/data";
import { asset, pct, prob, REPORT_URL } from "@/lib/format";
import { reducedMotion } from "@/lib/dom";

// Desktop spots are % of the hero (from the Figma frame); below 1100 px they are % of the photo band under the copy.
const SPOTS = [[25.8, 68.7], [52.8, 63.6], [75.7, 72.6]], PHONE_SPOTS = [[8, 60], [40, 26], [70, 64]];

export default function Hero({ weekly, files, typeLabel }: { weekly: Weekly; files: HeroFile[]; typeLabel: string }) {
  const hero = useRef<HTMLElement>(null), flagsBox = useRef<HTMLDivElement>(null), scanLine = useRef<HTMLDivElement>(null);
  const pixelCanvas = useRef<HTMLCanvasElement>(null), flagRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const [tip, setTip] = useState<null | { i: number; left: number; top: number }>(null);
  const [typed, setTyped] = useState(-1);   // rows of the console shown so far (-1 until JavaScript runs: then all show)

  const m = weekly.models.zerodrift;
  const spikeFpr = Math.max(...m.fpr), spike = m.week[m.fpr.indexOf(spikeFpr)];
  const rows = m.week.length + 1;

  // console rail: one row every 70 ms after 1.2 s
  useEffect(() => {
    if (reducedMotion()) { setTyped(rows); return; }
    setTyped(0);
    let i = 0, timer = window.setTimeout(function next() { i += 1; setTyped(i); if (i < rows) timer = window.setTimeout(next, 70); }, 1200);
    return () => window.clearTimeout(timer);
  }, [rows]);

  useEffect(() => {
    const heroEl = hero.current!, flags = flagsBox.current!, line = scanLine.current!, canvas = pixelCanvas.current!;
    const flagEls = flagRefs.current.filter(Boolean) as HTMLButtonElement[];
    const inBand = () => getComputedStyle(flags).position !== "static";
    const layoutBand = () => {
      if (inBand()) heroEl.style.setProperty("--band-end", `${flags.offsetTop + flags.offsetHeight}px`);
      else heroEl.style.removeProperty("--band-end");
    };
    layoutBand();
    window.addEventListener("resize", layoutBand);
    const timers: number[] = [];
    let stopped = false;

    // ---- scan line: sweep down and back, rest 1.5 s, repeat; boxes fade in as the line first passes them ----
    const top = () => (inBand() ? flags.offsetTop : 56);
    const bottom = () => (inBand() ? flags.offsetTop + flags.offsetHeight : heroEl.clientHeight - 80);
    const flagTop = (f: HTMLElement) => (inBand() ? flags.offsetTop : 0) + f.offsetTop;
    if (reducedMotion()) {
      line.style.transform = `translateY(${Math.round(inBand() ? (top() + bottom()) / 2 : heroEl.clientHeight * 0.61)}px)`;
      flagEls.forEach((f) => { f.style.opacity = "1"; });
    } else {
      flagEls.forEach((f) => { f.style.opacity = "0"; });
      line.style.opacity = "0";
      const opts: KeyframeAnimationOptions = { duration: 5000, easing: "cubic-bezier(0.23, 1, 0.32, 1)", direction: "alternate", iterations: 2, fill: "forwards" };
      timers.push(window.setTimeout(() => {
        line.style.opacity = "1";
        const frames = [{ transform: `translateY(${top()}px)` }, { transform: `translateY(${bottom()}px)` }];
        const sweep = () => line.animate(frames, opts);
        const first = sweep();
        const shown = new Set<HTMLElement>();
        (function watch() {
          if (stopped) return;
          const y = new DOMMatrixReadOnly(getComputedStyle(line).transform).m42;
          flagEls.forEach((f) => {
            if (!shown.has(f) && y >= flagTop(f)) { shown.add(f); f.animate([{ opacity: 0, transform: "scale(.96)" }, { opacity: 1, transform: "none" }], { duration: 300, fill: "forwards" }); f.style.opacity = "1"; }
          });
          if (shown.size < flagEls.length && first.playState === "running") requestAnimationFrame(watch);
          else flagEls.forEach((f) => { f.style.opacity = "1"; });
        })();
        const again = () => { if (!stopped) timers.push(window.setTimeout(() => { sweep().onfinish = again; }, 1500)); };
        first.onfinish = again;
      }, 2000));
    }

    // ---- pixel band: about 12 frames a second, paused when off screen or in a hidden tab ----
    const ctx = canvas.getContext("2d")!, size = 24, bandRows = 4;
    let cols = 0, cur: number[] = [], target: number[] = [], visible = true, last = 0, raf = 0;
    const weight = (r: number) => Math.max(0, 1 - Math.abs(r - 1.5) / 2.2);
    const paint = () => {
      ctx.clearRect(0, 0, canvas.clientWidth, bandRows * size);
      cur.forEach((a, i) => { if (a > 0.01) { ctx.fillStyle = `rgba(46,242,196,${a.toFixed(3)})`; ctx.fillRect((i % cols) * size, Math.floor(i / cols) * size, size, size); } });
    };
    const setup = () => {
      const dpr = window.devicePixelRatio || 1;
      cols = Math.ceil(canvas.clientWidth / size);
      canvas.width = canvas.clientWidth * dpr; canvas.height = bandRows * size * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      cur = Array.from({ length: bandRows * cols }, (_, i) => Math.random() * 0.28 * weight(Math.floor(i / cols)));
      target = cur.slice();
      paint();
    };
    const tick = (t: number) => {
      if (stopped) return;
      if (visible && !document.hidden && t - last > 80) {
        if (t % 160 < 90) for (let k = 0; k < cur.length * 0.15; k++) { const i = (Math.random() * cur.length) | 0; target[i] = Math.random() * 0.28 * weight(Math.floor(i / cols)); }
        cur = cur.map((a, i) => a + (target[i] - a) * 0.5);
        paint(); last = t;
      }
      raf = requestAnimationFrame(tick);
    };
    setup();
    window.addEventListener("resize", setup);
    let io: IntersectionObserver | null = null;
    if (!reducedMotion()) {
      io = new IntersectionObserver((e) => { visible = e[0].isIntersecting; });
      io.observe(canvas);
      canvas.style.opacity = "0";
      timers.push(window.setTimeout(() => { canvas.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 400, fill: "forwards" }); raf = requestAnimationFrame(tick); }, 1600));
    }
    return () => {
      stopped = true;
      timers.forEach((t) => window.clearTimeout(t));
      cancelAnimationFrame(raf);
      io?.disconnect();
      line.getAnimations().forEach((a) => a.cancel());
      window.removeEventListener("resize", layoutBand);
      window.removeEventListener("resize", setup);
    };
  }, []);

  const showTip = (i: number) => {
    const b = flagRefs.current[i], flags = flagsBox.current, heroEl = hero.current;
    if (!b || !flags || !heroEl) return;
    const base = (getComputedStyle(flags).position !== "static" ? flags : heroEl).getBoundingClientRect(), r = b.getBoundingClientRect();
    setTip({ i, left: Math.max(0, Math.min(r.left - base.left, base.width - 290)), top: r.bottom - base.top + 10 });
  };
  const tipFile = tip ? files[tip.i] : null;

  return (
    <section className="hero" id="top" aria-labelledby="hero-title" ref={hero}>
      <img className="photo load-photo" src={asset("/img/hero-skyline.webp")} srcSet={`${asset("/img/hero-skyline.webp")} 1440w, ${asset("/img/hero-skyline@2x.webp")} 2880w`}
        sizes="100vw" alt="" width={1440} height={780} fetchPriority="high" />
      <div className="fade-top" />
      <canvas className="pixels" ref={pixelCanvas} aria-hidden="true" />
      <div className="scan" ref={scanLine} aria-hidden="true" />
      <div id="flags" ref={flagsBox}>
        {files.map((f, i) => {
          const lg = f.lgbm ?? { probability: NaN, flagged: false };
          const isLgbm = f.label === "LGBM ONLY";
          return (
            <button key={`${f.split}:${f.row}`} ref={(n) => { flagRefs.current[i] = n; }} className={`flag${isLgbm ? " lgbm" : ""}`} aria-describedby="flag-tip"
              style={{ ["--x" as string]: `${SPOTS[i][0]}%`, ["--y" as string]: `${SPOTS[i][1]}%`, ["--mx" as string]: `${PHONE_SPOTS[i][0]}%`, ["--my" as string]: `${PHONE_SPOTS[i][1]}%` }}
              aria-label={`Challenge file ${f.sha256.slice(0, 10)}, ${f.family || "no family"}: ZeroDrift ${f.flagged ? "flags it" : "misses it"} at ${prob(f.probability)}, LightGBM ${lg.flagged ? "flags it" : "misses it"} at ${prob(lg.probability)}`}
              onMouseEnter={() => showTip(i)} onMouseLeave={() => setTip(null)} onFocus={() => showTip(i)} onBlur={() => setTip(null)}
              onClick={() => (tip?.i === i ? setTip(null) : showTip(i))}>
              <span className="tag" aria-hidden="true">{`${f.label} · p ${(isLgbm ? lg.probability : f.probability).toFixed(2)}`}</span>
            </button>
          );
        })}
        <div className="tip" id="flag-tip" role="tooltip" hidden={!tipFile} style={tip ? { left: tip.left, top: tip.top } : undefined}>
          {tipFile && <TipBody f={tipFile} />}
        </div>
      </div>
      <div className="fade-bottom" />
      <div className="copy">
        <h1 id="hero-title">
          <span className="line"><span className="load-line" style={{ animationDelay: ".6s" }}>Malware drifts.</span></span>
          <span className="line"><span className="load-line" style={{ animationDelay: ".72s" }}>Detectors have to keep up.</span></span>
        </h1>
        <p className="intro load-up" style={{ animationDelay: "1s" }}>ZeroDrift is a residual-MLP malware detector on pre-extracted EMBER2024 features. It does not beat LightGBM. The result worth your time is what happens after the week-31 drift shock, and how little labelled data it takes to recover.</p>
        <div className="ctas load-up" style={{ animationDelay: "1.08s" }}>
          <Link className="btn primary" href="/explorer/">Explore a sample →</Link>
          <a className="btn" href={REPORT_URL}>Read the report</a>
        </div>
      </div>
      <div className="rail-slot">
        <aside className="rail load" id="console" aria-label="Weekly results console" style={{ animationDelay: "1.2s" }}>
          <div className="head"><span className="dot" aria-hidden="true" /><b>CONSOLE.LOG</b><span>weekly.json · {typeLabel} · zerodrift</span></div>
          <div className="body">
            {m.week.map((wk, i) => (typed < 0 || i < typed) && (
              <Fragment key={wk}>
                <span className="muted">{`wk ${wk}  `}</span><span className="g">{`tpr@1% ${m.tpr_at_1fpr[i].toFixed(4)}  `}</span>
                <span className={wk === spike ? "r" : ""}>{`fpr ${m.fpr[i].toFixed(4)}`}</span>{"\n"}
              </Fragment>
            ))}
            {(typed < 0 || typed >= rows) && <><span className="r">{`> week ${spike}: false alarms spike to ${pct(spikeFpr, 2)}`}</span><span className="cursor" aria-hidden="true" /></>}
          </div>
        </aside>
      </div>
      <div className="captions">
        <span>Each box marks a real challenge file: hover or tap it. The photo is an illustration.</span>
        <span className="safety">We only use pre-extracted numeric features. No binaries are downloaded or run.</span>
      </div>
    </section>
  );
}

function TipBody({ f }: { f: HeroFile }) {
  const lg = f.lgbm ?? { probability: NaN, flagged: false };
  const lgFirst = lg.flagged && !f.flagged;
  const zd = <div key="zd">ZeroDrift: {f.flagged && !lgFirst ? <b>{`flagged · ${prob(f.probability)}`}</b> : <span>{`${f.flagged ? "flagged" : "missed"} · ${prob(f.probability)}`}</span>}</div>;
  const lgb = <div key="lg">LightGBM: {lg.flagged ? <b>{`flagged · ${prob(lg.probability)}`}</b> : <span>{`missed · ${prob(lg.probability)}`}</span>}</div>;
  return (
    <>
      <div className="t">{`challenge file · week ${f.week}`}</div>
      <div>{f.sha256.slice(0, 16)}</div>
      <div>{`family ${f.family || "none"}`}</div>
      {lgFirst ? [lgb, zd] : [zd, lgb]}
    </>
  );
}
