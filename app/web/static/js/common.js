// Shared by both pages: small DOM helpers, number formats, the menu, and the scroll reveals.
// Text that comes from data is always set as text (textContent), never as HTML.
"use strict";

const ZD = (() => {
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");

  function el(tag, props = {}, ...children) {
    const node = props.svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "svg" || v === undefined || v === null || v === false) continue;
      if (k === "class") node.setAttribute("class", v);
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) node.append(c instanceof Node ? c : String(c));
    return node;
  }
  const svg = (tag, props = {}, ...children) => el(tag, { ...props, svg: true }, ...children);
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
  const prob = (x) => (x < 0.001 ? "<0.1%" : x > 0.999 ? ">99.9%" : pct(x));
  const p2 = (x) => (x < 0.005 ? "<0.01" : x > 0.995 ? ">0.99" : x.toFixed(2));
  const pts = (x, d = 1) => `${x >= 0 ? "+" : "−"}${Math.abs(100 * x).toFixed(d)}`;
  const typeName = (t) => (t === "Dot_Net" ? ".NET" : t);
  const shortSha = (s) => (s ? s.slice(0, 10) : "pasted record");

  async function api(path, options) {
    const r = await fetch(path, options);
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.detail || `Request failed (${r.status})`);
    return body;
  }
  function toast(message) {
    const t = el("div", { class: "card", role: "status", style: "position:fixed;right:20px;bottom:100px;z-index:90;max-width:360px;font-size:14px" }, message);
    document.body.append(t);
    setTimeout(() => t.remove(), 4500);
  }

  // Mobile menu: a full-screen overlay, closed by its button, a link or Escape.
  function menu() {
    theme();
    const open = $("#menu-open"), box = $("#menu"), close = $("#menu-close");
    if (!open || !box) return;
    const set = (on) => {
      box.hidden = !on;
      open.setAttribute("aria-expanded", String(on));
      document.body.style.overflow = on ? "hidden" : "";
      (on ? close : open).focus();
    };
    open.addEventListener("click", () => set(true));
    close.addEventListener("click", () => set(false));
    box.addEventListener("click", (e) => { if (e.target.closest("a")) set(false); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !box.hidden) set(false); });
  }

  // Sections and cards rise in once as they come into view. With reduced motion, everything is simply there.
  function reveals(root = document) {
    document.documentElement.classList.add("js");
    const items = $$(".reveal", root);
    if (reduced.matches || !("IntersectionObserver" in window)) return;
    items.forEach((n) => n.classList.add("pending"));
    const io = new IntersectionObserver((entries) => entries.forEach((e) => {
      if (!e.isIntersecting) return;
      e.target.classList.replace("pending", "go");
      io.unobserve(e.target);
    }), { threshold: 0.2 });
    items.forEach((n) => io.observe(n));
  }

  // Run fn once, the first time the element is 40% in view (charts draw in).
  function onView(node, fn) {
    if (reduced.matches || !("IntersectionObserver" in window)) { fn(true); return; }
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) { io.disconnect(); fn(false); }
    }, { threshold: 0.4 });
    io.observe(node);
  }

  // Numbers count up once (900 ms) when the element is 40% in view. The final text is set first, so screen
  // readers and reduced motion always get the real value; only the digits shown on screen are tweened.
  function countUp(node) {
    const final = node.textContent, nums = [...final.matchAll(/\d+(?:\.\d+)?/g)];
    if (!nums.length) return;
    onView(node, (instant) => {
      if (instant) return;
      node.setAttribute("aria-label", final);
      const t0 = performance.now(), ease = (t) => 1 - Math.pow(1 - t, 4);
      (function frame(now) {
        const k = ease(Math.min(1, (now - t0) / 900));
        node.textContent = final.replace(/\d+(?:\.\d+)?/g, (m) => { const dec = (m.split(".")[1] || "").length; return (parseFloat(m) * k).toFixed(dec); });
        if (k < 1) requestAnimationFrame(frame); else { node.textContent = final; node.removeAttribute("aria-label"); }
      })(t0);
    });
  }

  // Light / dark theme. Dark is the design default; the choice is kept in this browser when storage works.
  // Charts and maps listen for the "zd-theme" event and redraw with the new colours.
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const isLight = () => document.documentElement.dataset.theme === "light";
  function theme() {
    const buttons = $$(".theme-btn");
    const sync = () => buttons.forEach((b) => {
      const next = isLight() ? "dark" : "light";
      b.setAttribute("aria-label", `Switch to the ${next} theme`);
      b.title = `Switch to the ${next} theme`;
      const label = b.querySelector(".t-label");
      if (label) label.textContent = next;
    });
    buttons.forEach((b) => b.addEventListener("click", () => {
      const light = !isLight();
      if (light) document.documentElement.dataset.theme = "light"; else delete document.documentElement.dataset.theme;
      try { localStorage.setItem("zd-theme", light ? "light" : "dark"); } catch (e) { /* storage off: the choice lasts for this page */ }
      sync();
      window.dispatchEvent(new Event("zd-theme"));
    }));
    sync();
  }

  // Toggle groups: buttons with aria-pressed; returns the setter.
  function toggle(group, onChange) {
    const buttons = $$("button", group);
    const set = (value) => {
      buttons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.value === value)));
      onChange(value);
    };
    buttons.forEach((b) => b.addEventListener("click", () => set(b.dataset.value)));
    return set;
  }

  return { reduced, el, svg, $, $$, pct, prob, p2, pts, typeName, shortSha, api, toast, menu, reveals, onView, countUp, toggle, theme, css, isLight };
})();
