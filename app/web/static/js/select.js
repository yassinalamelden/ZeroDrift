// A dropdown that looks like the rest of the site, built on top of a native <select>.
// The <select> stays in the page as the source of truth: code reads and sets select.value and listens for "change"
// as before. This draws a button and a list box (the WAI-ARIA listbox pattern) and keeps the two in step.
//   keyboard: Down/Up/Enter/Space open; Up/Down/Home/End/PageUp/PageDown move; Enter picks; Esc closes; letters jump
//   long lists (wifi.viewer: more than SEARCH_AT options) get a search box
//   <option data-count="12"> shows a count on the right; <option data-note="..."> a second line
// Everything from data is set as text, never as HTML.
"use strict";

(() => {
  const { el } = ZD;
  const SEARCH_AT = 8;
  const valueProp = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value");
  let uid = 0;

  function enhance(native) {
    if (native.dataset.zs) return native.zsApi;
    native.dataset.zs = "1";
    const id = `zs${++uid}`;
    const label = native.id && document.querySelector(`label[for="${native.id}"]`);
    const wrap = el("div", { class: "zs" });
    const text = el("span", { class: "zs-value" });
    const count = el("span", { class: "zs-count" });
    const button = el("button", { type: "button", class: "zs-btn", id: `${id}-btn`, "aria-haspopup": "listbox", "aria-expanded": "false",
                                  "aria-controls": `${id}-list` },
      text, count, el("span", { class: "zs-chev", "aria-hidden": "true" }));
    if (label) { label.id = label.id || `${id}-label`; button.setAttribute("aria-labelledby", `${label.id} ${id}-btn`); label.htmlFor = `${id}-btn`; }
    const search = el("input", { class: "zs-search", type: "search", placeholder: "Search…", autocomplete: "off", "aria-label": "Search the options",
                                 "aria-controls": `${id}-list` });
    const list = el("ul", { class: "zs-list", role: "listbox", id: `${id}-list`, tabindex: "-1" });
    const empty = el("p", { class: "zs-empty", text: "No match", hidden: true });
    const pop = el("div", { class: "zs-pop", hidden: true }, search, list, empty);
    wrap.append(button, pop);
    native.after(wrap);
    native.classList.add("zs-native");
    native.tabIndex = -1;
    native.setAttribute("aria-hidden", "true");

    let items = [], active = -1, typed = "", typedAt = 0;

    const options = () => [...native.options];
    function render() {
      const opts = options(), q = search.value.trim().toLowerCase();
      items = opts.map((o, i) => ({ o, i })).filter(({ o }) => !q || o.text.toLowerCase().includes(q) || (o.dataset.note || "").toLowerCase().includes(q));
      list.replaceChildren(...items.map(({ o, i }, k) => el("li", {
        role: "option", id: `${id}-o${i}`, class: `zs-opt${o.disabled ? " off" : ""}`, "aria-selected": String(o.selected), "aria-disabled": o.disabled ? "true" : undefined,
        "data-k": String(k), title: o.title || undefined,
      }, el("span", { class: "zs-tick", "aria-hidden": "true" }), el("span", { class: "zs-t" }, el("span", { text: o.text }),
        o.dataset.note ? el("small", { text: o.dataset.note }) : null),
      o.dataset.count ? el("span", { class: "zs-n", text: o.dataset.count }) : null)));
      empty.hidden = items.length > 0;
      search.hidden = opts.length <= SEARCH_AT;
      setActive(Math.max(0, items.findIndex(({ o }) => o.selected)), false);
    }
    function sync() {
      const o = native.options[native.selectedIndex];
      text.textContent = o ? o.text : "";
      count.textContent = o && o.dataset.count ? o.dataset.count : "";
      count.hidden = !count.textContent;
      button.disabled = native.disabled;
      wrap.classList.toggle("is-empty", !native.value);
      if (!pop.hidden) render();
    }
    function setActive(k, scroll = true) {
      if (!items.length) { active = -1; list.removeAttribute("aria-activedescendant"); return; }
      active = Math.max(0, Math.min(items.length - 1, k));
      [...list.children].forEach((li, j) => li.classList.toggle("active", j === active));
      const li = list.children[active];
      list.setAttribute("aria-activedescendant", li.id);
      search.setAttribute("aria-activedescendant", li.id);
      if (scroll) li.scrollIntoView({ block: "nearest" });
    }
    function move(step) {
      if (!items.length) return;
      let k = active;
      for (let n = 0; n < items.length; n++) {
        k = Math.max(0, Math.min(items.length - 1, k + step));
        if (!items[k].o.disabled) break;
        if (k === 0 || k === items.length - 1) break;
      }
      setActive(k);
    }
    function choose(k) {
      const item = items[k];
      if (!item || item.o.disabled) return;
      const changed = native.selectedIndex !== item.i;
      native.selectedIndex = item.i;
      sync();
      close(true);
      if (changed) native.dispatchEvent(new Event("change", { bubbles: true }));
    }
    function open() {
      if (button.disabled || !pop.hidden) return;
      search.value = "";
      pop.hidden = false;
      button.setAttribute("aria-expanded", "true");
      render();
      place();
      (search.hidden ? list : search).focus({ preventScroll: true });
      document.addEventListener("pointerdown", outside, true);
      window.addEventListener("resize", place);
      window.addEventListener("scroll", place, true);
    }
    function close(focus) {
      if (pop.hidden) return;
      pop.hidden = true;
      button.setAttribute("aria-expanded", "false");
      document.removeEventListener("pointerdown", outside, true);
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
      if (focus) button.focus({ preventScroll: true });
    }
    function outside(e) { if (!wrap.contains(e.target)) close(false); }
    function place() {  // open upwards when there is not room below, and keep the list inside the window
      const r = button.getBoundingClientRect(), below = window.innerHeight - r.bottom, above = r.top;
      const up = below < 280 && above > below;
      wrap.classList.toggle("up", up);
      pop.style.maxHeight = `${Math.max(160, Math.min(360, (up ? above : below) - 16))}px`;
      const overflow = r.left + pop.offsetWidth - (document.documentElement.clientWidth - 8);
      pop.style.left = overflow > 0 ? `${-Math.min(overflow, r.left - 8)}px` : "0px";
    }
    function jump(ch) {  // type a letter (or a few) to move to the next option that starts with them
      const now = Date.now();
      typed = now - typedAt > 700 ? ch : typed + ch;
      typedAt = now;
      const opts = pop.hidden ? options().map((o, i) => ({ o, i })) : items;
      const from = pop.hidden ? native.selectedIndex : active;
      const n = opts.length;
      // one letter (or the same letter again): the next match after the current option, so repeats cycle;
      // a longer prefix: the first match from the current option on
      const cycle = [...typed].every((c) => c === typed[0]), q = cycle ? typed[0] : typed;
      for (let s = cycle ? 1 : 0; s < n + 1; s++) {
        const k = (Math.max(from, 0) + s) % n;
        if (!opts[k].o.disabled && opts[k].o.text.toLowerCase().startsWith(q)) {
          if (pop.hidden) { if (native.selectedIndex !== opts[k].i) { native.selectedIndex = opts[k].i; sync(); native.dispatchEvent(new Event("change", { bubbles: true })); } }
          else setActive(k);
          return;
        }
      }
    }
    function keys(e) {
      const openKeys = ["ArrowDown", "ArrowUp", "Enter", " "];
      if (pop.hidden) {
        if (openKeys.includes(e.key) || (e.key === "ArrowDown" && e.altKey)) { e.preventDefault(); open(); }
        else if (e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) jump(e.key.toLowerCase());
        return;
      }
      const page = 8;
      switch (e.key) {
        case "ArrowDown": e.preventDefault(); move(1); break;
        case "ArrowUp": e.preventDefault(); if (e.altKey) choose(active); else move(-1); break;
        case "PageDown": e.preventDefault(); move(page); break;
        case "PageUp": e.preventDefault(); move(-page); break;
        case "Home": if (e.target !== search) { e.preventDefault(); setActive(0); } break;
        case "End": if (e.target !== search) { e.preventDefault(); setActive(items.length - 1); } break;
        case "Enter": e.preventDefault(); choose(active); break;
        case " ": if (e.target !== search) { e.preventDefault(); choose(active); } break;
        case "Escape": e.preventDefault(); e.stopPropagation(); close(true); break;
        case "Tab": close(false); break;
        default:
          if (e.target !== search && e.key.length === 1 && !e.ctrlKey && !e.metaKey) jump(e.key.toLowerCase());
      }
    }

    button.addEventListener("click", () => (pop.hidden ? open() : close(true)));
    button.addEventListener("keydown", keys);
    pop.addEventListener("keydown", keys);
    search.addEventListener("input", () => { render(); setActive(0); });
    list.addEventListener("click", (e) => { const li = e.target.closest("li"); if (li) choose(+li.dataset.k); });
    list.addEventListener("pointermove", (e) => { const li = e.target.closest("li"); if (li && +li.dataset.k !== active) setActive(+li.dataset.k, false); });

    // Keep in step when code changes the <select>: new options, select.value = ..., disabled
    new MutationObserver(sync).observe(native, { childList: true, subtree: true, attributes: true, attributeFilter: ["disabled"] });
    Object.defineProperty(native, "value", {
      configurable: true,
      get() { return valueProp.get.call(this); },
      set(v) { valueProp.set.call(this, v); sync(); },
    });
    native.addEventListener("change", sync);
    sync();
    native.zsApi = { open, close, sync, button };
    return native.zsApi;
  }

  ZD.select = enhance;
})();
