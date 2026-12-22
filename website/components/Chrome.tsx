"use client";
// Navigation shared by both pages: the phone top bar with its full-screen menu, the home page's file tabs and pill
// nav (both follow the section in view), the explorer's top pill, and the scroll reveals.
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { inView } from "motion";
import ThemeButton from "./ThemeButton";
import { reducedMotion } from "@/lib/dom";

const Brand = ({ href = "/" }: { href?: string }) => (
  href.startsWith("#") ? <a className="brand" href={href}><i aria-hidden="true" />ZeroDrift</a>
    : <Link className="brand" href={href}><i aria-hidden="true" />ZeroDrift</Link>
);

export function Menu({ links, explorerCurrent = false }: { links: [string, string][]; explorerCurrent?: boolean }) {
  const [open, setOpen] = useState(false);
  const openRef = useRef<HTMLButtonElement>(null), closeRef = useRef<HTMLButtonElement>(null);
  const first = useRef(true);
  useEffect(() => {
    document.body.style.overflow = open ? "hidden" : "";
    if (first.current) { first.current = false; return; }
    (open ? closeRef : openRef).current?.focus();
  }, [open]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("keydown", key);
    return () => document.removeEventListener("keydown", key);
  }, []);
  return (
    <>
      <header className="topbar">
        <Brand />
        <div className="top-actions">
          <ThemeButton />
          <button ref={openRef} className="menu-btn" aria-expanded={open} aria-controls="menu" onClick={() => setOpen(true)}>Menu</button>
        </div>
      </header>
      <div className="overlay" id="menu" hidden={!open} onClick={(e) => { if ((e.target as HTMLElement).closest("a")) setOpen(false); }}>
        <div className="row"><Brand /><button ref={closeRef} className="menu-btn" onClick={() => setOpen(false)}>Close</button></div>
        <nav aria-label="Menu">{links.map(([href, text]) => <a key={href} href={href}>{text}</a>)}</nav>
        <Link className="btn primary" href="/explorer/" aria-current={explorerCurrent ? "page" : undefined}>Explorer</Link>
      </div>
    </>
  );
}

// Which tab / pill link lights up for each section of the home page.
const GROUPS: Record<string, string> = { top: "top", problem: "top", results: "results", drift: "drift", ageing: "drift", continual: "continual", map: "map", fails: "map", team: "team" };
const TABS: [string, string][] = [["top", "index.page"], ["results", "results.section"], ["drift", "drift.section"], ["continual", "continual.section"], ["map", "map.section"], ["team", "report.section"]];
const PILL: [string, string][] = [["results", "Results"], ["drift", "Drift"], ["continual", "Continual"], ["map", "Map"], ["team", "Report"]];

export function HomeNav() {
  const [active, setActive] = useState("top");
  const [rest, setRest] = useState(true);
  const list = useRef<HTMLDivElement>(null), bar = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const io = new IntersectionObserver((entries) => entries.forEach((e) => { if (e.isIntersecting) setActive(GROUPS[e.target.id]); }), { rootMargin: "-45% 0px -54% 0px" });
    Object.keys(GROUPS).forEach((id) => { const n = document.getElementById(id); if (n) io.observe(n); });
    // The pill waits until the reader scrolls, so it never covers the hero captions.
    const onScroll = () => setRest(window.scrollY < 120);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => { io.disconnect(); window.removeEventListener("scroll", onScroll); };
  }, []);
  useEffect(() => {   // slide the tab underline, and keep the active tab visible in the scrolling strip
    const place = () => {
      const t = list.current?.querySelector<HTMLAnchorElement>("a.active");
      if (!t || !bar.current || !list.current) return;
      bar.current.style.width = `${t.offsetWidth}px`;
      bar.current.style.transform = `translateX(${t.offsetLeft}px)`;
      list.current.scrollTo({ left: t.offsetLeft - (list.current.clientWidth - t.offsetWidth) / 2, behavior: reducedMotion() ? "auto" : "smooth" });
    };
    place();
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [active]);
  return (
    <>
      <nav className="tabs" aria-label="Sections">
        <div className="list" ref={list}>
          {TABS.map(([id, text]) => (
            <a key={id} href={`#${id}`} className={active === id ? "active" : undefined} aria-current={active === id ? "true" : undefined}>{text}</a>
          ))}
          <span className="bar" ref={bar} aria-hidden="true" />
        </div>
        <div className="tab-end"><ThemeButton variant="tab" /><a className="log" href="#console">console.log</a></div>
      </nav>
      <nav className={`pill${rest ? " rest" : ""}`} aria-label="Primary">
        <Brand href="#top" />
        {PILL.map(([id, text]) => <a key={id} className={`link${active === id ? " active" : ""}`} href={`#${id}`}>{text}</a>)}
        <Link className="btn primary" href="/explorer/">Explorer</Link>
      </nav>
    </>
  );
}

export function ExplorerPill() {
  return (
    <nav className="pill top" aria-label="Primary">
      <Brand />
      {PILL.map(([id, text]) => <Link key={id} className="link" href={`/#${id}`}>{text}</Link>)}
      <Link className="btn primary" href="/explorer/" aria-current="page">Explorer</Link>
      <ThemeButton />
    </nav>
  );
}

/** Sections and cards rise in once as they come into view (motion's inView). With reduced motion, everything is simply there. */
export function Reveals() {
  useEffect(() => {
    document.documentElement.classList.add("js");
    if (reducedMotion()) return;
    const items = [...document.querySelectorAll<HTMLElement>(".reveal:not(.go)")];
    items.forEach((n) => n.classList.add("pending"));
    const stops = items.map((n) => inView(n, () => { n.classList.replace("pending", "go"); }, { amount: 0.2 }));
    return () => stops.forEach((stop) => stop());
  }, []);
  return null;
}
