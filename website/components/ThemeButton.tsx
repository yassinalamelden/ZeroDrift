"use client";
// Light / dark theme. Dark is the design default; the choice is kept in this browser when storage works.
// The inline script in app/layout.tsx applies a saved choice before the first paint.
import { useEffect, useState } from "react";
import { THEME_EVENT } from "@/lib/dom";

const Icon = () => (
  <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
    <circle cx="8" cy="8" r="6.25" fill="none" stroke="currentColor" strokeWidth="1.5" />
    <path d="M8 1.75a6.25 6.25 0 0 1 0 12.5z" fill="currentColor" />
  </svg>
);

export default function ThemeButton({ variant = "icon" }: { variant?: "icon" | "tab" }) {
  const [light, setLight] = useState(false);
  useEffect(() => {
    const sync = () => setLight(document.documentElement.dataset.theme === "light");
    sync();
    window.addEventListener(THEME_EVENT, sync);
    return () => window.removeEventListener(THEME_EVENT, sync);
  }, []);
  const next = light ? "dark" : "light";
  const flip = () => {
    if (light) delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = "light";
    try { localStorage.setItem("zd-theme", light ? "dark" : "light"); } catch { /* storage off: the choice lasts for this page */ }
    window.dispatchEvent(new Event(THEME_EVENT));
  };
  return (
    <button type="button" className={`theme-btn ${variant === "tab" ? "tab-theme" : "icon"}`} onClick={flip}
      aria-label={`Switch to the ${next} theme`} title={`Switch to the ${next} theme`}>
      <Icon />{variant === "tab" && <span className="t-label">{next}</span>}
    </button>
  );
}
