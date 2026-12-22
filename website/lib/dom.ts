// Small helpers for the parts drawn outside React (SVG charts, the map tooltip). Data is always set as text.

type Props = Record<string, string | number | boolean | null | undefined | EventListener>;
type Child = Node | string | number | null | undefined | false;

function make(node: Element, props: Props, children: (Child | Child[])[]) {
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "text") node.textContent = String(v);
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v as EventListener);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) node.append(c instanceof Node ? c : String(c));
  return node;
}

export const el = (tag: string, props: Props = {}, ...children: (Child | Child[])[]) =>
  make(document.createElement(tag), props, children) as HTMLElement;
export const svg = (tag: string, props: Props = {}, ...children: (Child | Child[])[]) =>
  make(document.createElementNS("http://www.w3.org/2000/svg", tag), props, children) as SVGElement;

export const reducedMotion = () => typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
export const cssVar = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const isLight = () => document.documentElement.dataset.theme === "light";

/** Run fn once, the first time the element is 40% in view. With reduced motion it runs at once with instant = true. */
export function onView(node: Element, fn: (instant: boolean) => void) {
  if (reducedMotion() || !("IntersectionObserver" in window)) { fn(true); return () => {}; }
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { io.disconnect(); fn(false); }
  }, { threshold: 0.4 });
  io.observe(node);
  return () => io.disconnect();
}

/** Theme changes are announced with this event so canvas and SVG drawings can redraw in the new colours. */
export const THEME_EVENT = "zd-theme";
