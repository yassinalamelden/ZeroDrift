# ZeroDrift demo website: build spec for Moamen

Everything needed to build the site so it looks and moves like the reference. Read all of it before writing code.

- **Reference:** Ethiack (ethiack.com), its hero section on Mobbin
  (mobbin.com/sites/sections/abe6c9ed-07cb-49c2-b154-bb98947d36e2) and the rest of that site's pages.
- **Design:** Figma file `XRST3vEBa8151AXNiZPSFO`, page "Site". Frames: Desktop/Home `1:2`, Desktop/Explorer `1:3`,
  Mobile/Home `1:4`. Hero scenes: desktop `17:296`, mobile `18:296`. Handoff note `14:296`. Do not edit the brief `1:5`.
- **Rule of precedence:** the Figma frame wins on layout and content. This file wins on motion, hover, scroll and
  everything Figma cannot show. Where this file says "VERIFY", open ethiack.com in devtools and read the real value
  before you hard-code it.

## 0. What is measured and what is not

| Source | What it gave | Confidence |
|---|---|---|
| Live ethiack.com (Chrome, 790px viewport) | fonts, accent and background colours, easing curve, transition times, keyframe names, h1 size and tracking, pinned-section technique, Nuxt (Vue) | Measured |
| Mobbin screenshots (768px previews) | placement of tabs, rail, pill nav, headline, photo, scan band; per-section layouts | Read by eye |
| Figma design | our layout, copy and numbers | Ours |
| Animation timings and the scan/pixel effect | not measurable from static screenshots | **Inferred. VERIFY by watching the live site and screen recording it** |

Measured at 790px wide, so sizes below are the narrow layout. Re-measure h1, nav and rail at 1440 and 390 before
finalising.

## 1. The look in one paragraph

A near-black teal page. One neon green does all the work: headline, active tab, buttons, nav fill. Text is huge,
light-weight grotesque for headlines, small monospace for labels and code. The page reads like a developer tool:
file-name tabs across the top, a code console down the right edge, a pill nav that floats at the bottom of the
screen. The hero is a green-tinted night photo of tower blocks, with a pixel-block glitch band and a thin scan line
over it. Nothing is rounded except the pill and the cards. Everything eases out fast and settles.

## 2. Tokens

**Replaced 2026-12-25:** the site now uses ZeroDrift's own identity. The current logo, colours and checks are in
[BRAND.md](BRAND.md); the table below is kept only as the record of the first palette.

**Decided 2026-12-21 (Nour): use Ethiack's values.** The Figma "Tokens" collection was updated to match, so Figma
and this table agree. Danger red, LightGBM orange, muted and line were kept (Ethiack has no equivalent, or the value
was not measured). Panel `#112529` is Ethiack's measured dark teal used as the card tone (inferred use, VERIFY against
their cards); accent-dim `#173B2B` is derived (accent at 15% over the background). In the table, the middle column is
what Ethiack measured, and the third is what Figma had before the swap, kept only so you can see what changed.

| Role | Ethiack (measured) = Figma now | Figma before | CSS variable |
|---|---|---|---|
| Page background | `#0B191B` | `#050F0E` | `--bg` |
| Deepest background | `#061217` | `#050F0E` | `--bg-deep` |
| Panel | `#112529` (heading colour on light chip) | `#0B1A18` | `--panel` |
| Accent (neon green) | `#5EFF88` | `#7CF29A` | `--accent` |
| Accent, pale | `#C8FFD9` | n/a | `--accent-pale` |
| Text | `#FFFFFF` | `#E6F2EF` | `--text` |
| Text on accent | `#04140C` | `#04140C` | `--on-accent` |
| Danger / malware flag | `#FF0015` (**not applied**: Figma keeps `#FF5C5C`; use `#FF5C5C`) | `#FF5C5C` | `--danger` |
| ZeroDrift | accent `#5EFF88` | `#7CF29A` | `--zd` |
| LightGBM (ours, unchanged) | n/a | `#F2A65A` | `--lgbm` |
| Line (kept) | n/a | `#16302B` | `--line` |
| Accent, dim (derived) | `#173B2B` | `#12382A` | `--accent-dim` |

Spacing scale 4, 8, 12, 16, 24, 32, 48, 64, 96. Radius sm 4, md 8, lg 12, pill 999.

## 3. Type

Ethiack uses paid fonts: FK Grotesk (Light, Regular, Medium), FK Grotesk Mono, FK Display (uppercase, tight), FK Raster
(pixel font for the big "ATTACKERS MOVE FASTER" lines). **Do not copy their font files.** Use free stand-ins and
accept the small difference:

| Ethiack | Use | Where |
|---|---|---|
| FK Grotesk Light/Regular | Space Grotesk 300/400/500 (Google Fonts) | headlines, body |
| FK Grotesk Mono | JetBrains Mono 400/500 | tabs, rail, labels, numbers |
| FK Display (uppercase) | Space Grotesk 500 uppercase, tracking -0.02em | section titles |
| FK Raster (pixel) | `Silkscreen` or `Pixelify Sans` (Google Fonts) | optional big pixel headline in the final CTA section only |

Measured on Ethiack: H1 is weight 400 (light face), size 5.6vw at 790px (44.4px), line-height 1.0 (44.4px),
letter-spacing -0.04em, colour accent, no uppercase. Section H2s are uppercase display, 24.8px to 31.2px at 790px,
line-height 0.9, letter-spacing -0.02em. Small labels are mono, uppercase, about 11px.

Our scale (from Figma): Display 64/68 (mobile 36), H1 40 (28), H2 24, Body 16, Small 13, Mono-Label 11 uppercase,
Mono-Number 28, Mono-Small 12. Headline tracking -0.04em as Ethiack. Use `clamp()` so type scales with the viewport
the way Ethiack does.

## 4. Page skeleton and placement

Desktop 1440. Hero scene is 1440 x 780, then the stats row (3 cards, 1120 wide, centred), then the sections in
Figma order: Problem, Results, Drift, How models age, Continual learning, Embedding map, Where it fails, Team, Footer.
Content width 1120. Mobile 375 with 24px side padding.

### 4.1 Hero scene (desktop 1440 x 780), every element absolute inside one relative container

| Layer (bottom to top) | Placement | Notes |
|---|---|---|
| Background | full | `--bg` |
| Skyline photo | full cover | Export from Figma layer "Skyline photo" as `hero-skyline.webp`, under 300 KB, with a 1x and 2x. `object-fit: cover; object-position: center bottom` |
| Top fade | top 0, height 420 | linear gradient `--bg` 100% to 0%, so the headline stays readable |
| Pixel scan band | y 430, height 96, full width | 24px squares, see 6.2 |
| Scan line | y 478, 2px | horizontal gradient transparent, accent, transparent |
| Flags (3) | desktop (372,536), (760,496), (1090,566) | red/orange outline boxes with a mono label above, see 6.4 |
| File tabs bar | top 0, height 32, full width | see 5 |
| Headline | x 64, y 88, width 860 | Display 64/68, accent colour, two lines |
| Intro paragraph | x 64, under headline +20 | Body 16, width 520, white |
| CTAs | under intro +20 | Primary "Explore a sample ->", Secondary "Read the report" |
| Console rail | x 1016, y 56, width 400 | see 7 |
| Bottom fade | bottom 110px | gradient to `--bg`, behind captions |
| Pill nav | **fixed, see 8** | in Figma it sits at y 690 |
| Illustration note | left 64, bottom 28 | mono 12, muted |
| Safety line | right 64, bottom 28 | mono 12, muted, always visible |

Mobile hero scene is 375 x 600: tabs strip (30 high, clips), headline Display-Mobile 36, intro 16, photo behind,
scan band at y 400, flags at (150,444) and (236,424), captions at the bottom.

Exact copy: headline "Malware drifts. / Detectors have to keep up."; intro "ZeroDrift is a residual-MLP malware
detector on pre-extracted EMBER2024 features. It does not beat LightGBM. The result worth your time is what happens
after the week-31 drift shock, and how little labelled data it takes to recover." Do not shorten the "does not beat
LightGBM" sentence.

## 5. File tabs (top bar)

Ethiack: a thin bar of mono tab names across the top (`Index.page`, `Issue.section`, `Hackian.section`, ...), the
active one in accent with a 2px accent underline, inactive in muted. On the far right, a separate `Console.log` tab.
It acts as scroll-spy: the active tab follows the section in view.

Ours: `index.page`, `results.section`, `drift.section`, `continual.section`, `map.section`, `report.section`, and
`console.log` pinned right. Mono 11, padding 8x16, bar height 32, panel background at 70% over the photo, 1px bottom
line. Behaviour:
- Click scrolls to the section (smooth, 700 ms, the easing in 9).
- Active tab follows the section via IntersectionObserver (threshold 0.5).
- The underline slides between tabs (transform, 500 ms), it does not jump.
- Mobile: horizontal strip, clipped, scrolls sideways, active tab scrolled into view.

## 6. Hero effects

Rule from the hero-effects method: the page works with no effects, each effect adds to what is there and never covers
the type, all of it is visible at 390px, and the final state is what stays on screen.

### 6.1 Load sequence (play once, 0.9 s apart at most, then hold)

| t (s) | What | How |
|---|---|---|
| 0.0 | page bg, tabs bar and pill nav fade in | opacity 0 to 1, 400 ms |
| 0.2 | skyline photo fades in and slowly scales 1.06 to 1.0 | opacity + transform, 1400 ms, ease-out |
| 0.6 | headline reveals line by line | each line translateY(24px) and opacity 0 to 1, 700 ms, 120 ms stagger; clip with overflow hidden so it slides out of a mask |
| 1.0 | intro and CTAs fade up | 500 ms, 80 ms stagger |
| 1.2 | console rail types its rows | see 7 |
| 1.6 | pixel band appears and starts flickering | see 6.2 |
| 2.0 | scan line makes its first sweep, flags fade in as it passes them | see 6.3, 6.4 |

With `prefers-reduced-motion: reduce`: jump straight to the final state, no sweep, no flicker, no typing, no parallax.

### 6.2 Pixel band (the glitch)

A 96px-tall strip, full width, made of 24px squares (4 rows by 60 columns). Each square is accent at a random opacity
0 to 0.28, strongest in the two middle rows and fading to the edges (opacity multiplier 1 minus distance from the
centre row divided by 2.2). Every 120 to 200 ms, re-randomise 15% of the squares with a 150 ms opacity transition.
Implement with one `<canvas>` (not 240 DOM nodes) drawn on a `requestAnimationFrame` throttled to about 8 fps, with
`mix-blend-mode: screen`. Pause when the hero is off-screen (IntersectionObserver) and when the tab is hidden.
VERIFY on ethiack.com: the real band sits at the top of the photo and bleeds downward, and the squares are bigger
near the edge. Match it by recording their hero.

### 6.3 Scan line

A 2px line, full width, accent with a horizontal fade at both ends, plus a soft glow (`box-shadow 0 0 16px accent at
50%`). It travels top to bottom of the photo area (y 56 to y 700) in 5 s with `cubic-bezier(0.23, 1, 0.32, 1)`
reversed on the way back, then pauses 1.5 s, and repeats. Use `transform: translateY` only. Stops with reduced motion,
sits at y 478.

### 6.4 Malware flags

Three boxes on the photo, each an outline (1.5px) with a 14% fill of its colour and a mono 10px label above:
`FLAGGED · p 0.97` (danger), `FLAGGED · p 0.91` (danger), `LGBM ONLY · p 0.88` (LightGBM orange). They sit on windows
of the photo.
- Appear when the scan line passes their y: opacity 0 to 1 and scale 0.96 to 1, 300 ms.
- Hover or focus: tooltip card (panel bg, line border, radius 8) shows "file, family, ZeroDrift verdict + score,
  LightGBM verdict + score". LightGBM is shown first and bold when it is right.
- They must be real `<button>`s with an accessible name. On touch, tap toggles the tooltip.
- **The probabilities are placeholders.** Replace with real rows from the embedding/sample data once it exists. Until
  then keep the "ILLUSTRATION" caption visible. Never present them as results.

### 6.5 Photo parallax (optional, last)

Skyline moves `translateY` at 0.2x scroll speed (hero only) and, on desktop, a 6px pointer-follow with easing.
Off on touch and with reduced motion. Do not ship it if it costs frames.

## 7. Console rail (right edge)

Panel, 400 wide on desktop, mono 12, line-height 1.8, header `CONSOLE.LOG   weekly.json · .NET · zerodrift` with a
green dot. Body is real weekly rows from `results/weekly/Dot_Net/*.csv` (wk 53 to 64: `tpr@1%`, `fpr`), the week-59
spike line in danger red: `> week 59: false alarms spike to 3.52%`.
- Rows type in one per 70 ms (characters or whole line, your call), cursor block blinking at 1 Hz at the end.
- Ethiack changes the rail's code text per section as you scroll. Do the same: each section sets its own snippet
  (results section shows the results.csv rows, continual shows the frozen vs updated numbers, and so on). Cross-fade
  200 ms. All numbers come from the CSVs, never typed.
- Hidden below 1100px wide. On mobile the rail becomes a card in the page flow (as in the Figma mobile frame).

## 8. Bottom pill nav

The reference keeps the pill at the bottom of the viewport on every section, not only the hero. (In our Figma it is
drawn inside the hero; build it as **fixed** for the whole page.)

- `position: fixed; left: 50%; bottom: 24px; transform: translateX(-50%); z-index: 50`.
- 576 x 62 on desktop, radius 999, accent-tinted fill (the Ethiack pill is solid light green), inner border 1px,
  backdrop blur 12px. Contents left to right: logo mark + "ZeroDrift", links Results, Drift, Continual, Map, Report,
  and a filled primary button "Explorer".
- Active link follows scroll-spy (same observer as the tabs), shown in accent with a small underline or filled chip.
- Hover on a link: colour muted to text, 300 ms, `cubic-bezier(0.23, 1, 0.32, 1)`. Primary button: background lightens
  and `translateY(-1px)`, 300 ms.
- Entrance: slides up 16px and fades in at t = 0 of the load sequence.
- Mobile (390): collapse to a shorter pill, logo + current section name + a Menu button that opens a full-screen
  overlay (Ethiack's overlay is `rgba(11,25,27,0.8)` with blur, links stacked large). Esc and a visible close button.
- Keyboard: real `<nav aria-label="Primary">` with `<a>` links, focus ring 2px accent, offset 2.
- It must never cover the safety line or the footer: add `padding-bottom: 96px` to the page end.

## 9. Scroll behaviour and motion tokens

Technique measured on Ethiack: sections use `position: sticky` "sticky-viewport" wrappers that pin a full-height scene
while the content inside changes, and a sticky gradient span sits behind. It is a Nuxt (Vue) site with CSS keyframes
(`loop`, `rotate-3d`, `fade-in`, `fade-out`, `imageLoading`), not GSAP. For us: Next.js with Tailwind and the `motion`
package, using CSS sticky for pinned sections and `useScroll`/IntersectionObserver for reveals. No scroll-jacking: the
browser's native scroll must stay in control.

Motion tokens (measured):
- Easing: `cubic-bezier(0.23, 1, 0.32, 1)` for everything interactive.
- Colour and border transitions: 300 ms. Transform transitions: 500 ms.
- Section reveals: opacity 0 and translateY 24px to rest, 600 ms, triggered at 20% in view, once.
- Section headings (uppercase display): reveal line by line like the hero headline.
- Cards: rise 16px and fade, 80 ms stagger.
- Charts: lines draw with `stroke-dashoffset` 1200 ms once when 40% in view; bars grow from the baseline 800 ms;
  numbers count up 900 ms. Never re-trigger on scroll back.
- Page transitions: none needed, single page plus the Explorer route.

## 10. Hover, focus and states

- Every interactive element has hover, focus-visible, active and disabled states, and the hover shows on keyboard
  focus too.
- Buttons: Primary (accent fill, `--on-accent` text) hover brightens 6% and lifts 1px; Secondary (transparent, 1px
  line border) hover border becomes accent, text white; pressed scales 0.98.
- Cards (stat, chart, team): hover border goes from `--line` to accent at 40%, 300 ms; no movement.
- Table rows: hover tints the row panel-2. The winner cell stays bold. **LightGBM is bold in every results row.**
- Filter chips and toggles (chart cards, Explorer): active state accent-dim fill with accent text. The Table view chip
  swaps the chart for a table of the same numbers.
- Embedding map: hover a point shows the sample tooltip; click selects it and opens the Explorer panel.
- Links: underline offset 3px, colour to accent on hover.
- Loading: images use a skeleton fade (`imageLoading` style: opacity 0.4 to 1). Empty and error states for the Explorer
  (no sample selected, data failed to load) must exist.

## 11. Honesty rules (non-negotiable, from the brief)

1. ZeroDrift does not beat LightGBM. Bold the winner per row. Headline stat card reads "LightGBM leads".
2. Headline finding is continual learning: +2.9 pts TPR at 1% FPR vs frozen (95% CI 1.9 to 4.0, weeks 33 to 64); false
   alarms 5.0% to 1.3%; threshold re-setting alone gives 1.5%, so say "most of the drop is recalibration".
3. Every number comes from `results/` CSVs (and `results/drift_cause/findings.md`) through a build script that writes
   JSON. Nothing is typed by hand.
4. Main results are one seed: footnote it.
5. Safety line always visible: "We only use pre-extracted numeric features. No binaries are downloaded or run."
6. Anything illustrative is labelled as such (flag probabilities, embedding-map layout, Explorer samples, the "Four
   challenge buckets" placeholder until `error_analysis.csv` exists).

## 12. Section reference (placement is in Figma; behaviour here)

| Section | Figma | Behaviour |
|---|---|---|
| Hero | 5:15 / 11:171 | Sections 4.1 to 8 above |
| Headline stats | inside Hero | 3 cards, rise in with stagger, numbers count up |
| Problem | 5:97 | heading reveal, two columns, fades |
| Results | 7:88 | table rows fade in, LightGBM bold; footnote with one-seed |
| Drift | 7:149 | line chart draws in, Win64 and .NET toggle, Table view chip |
| How models age | 8:87 | before/after bars grow, toggle train window |
| Continual learning | 8:160 | the headline section: CI bars with the recalibration callout; this section gets the most polish |
| Embedding map | 9:117 | scatter fades in point by point (600 ms total), hover tooltips, filter chips, legend |
| Where it fails | 9:862 | real challenge-detection bars; "Four challenge buckets" stays a dashed placeholder until `error_analysis.csv` exists |
| Team | 9:907 | three cards: Yassin Mahmoud Alam Elden (lead, main model), Nour Atef (LightGBM baseline, robustness and continual), Moamen Fouad (data, evaluation, demo) |
| Footer | 9:951 | safety line, repo link, course and university credit |
| Explorer | 1:3 | filters, sample list, score against threshold 1.7069 (P about 0.85), mini map with 8 neighbours, note "real demo uses 128-d" |

## 13. Stack, data and repo

- Next.js (static export), TypeScript, Tailwind, `motion`. Fonts self-hosted through `next/font`.
- `scripts/build-data.*` reads `results/*.csv` and writes `public/data/*.json` at build time. CI fails if a number on
  the page is not from that JSON.
- Photo: `public/hero-skyline.webp` (+2x, under 300 KB each), exported from Figma before the Figma link expires.
- Deploy: GitHub Pages from the repo (static export, `basePath` set to the repo name).
- Git: work on a branch of `github.com/yassinalamelden/ZeroDrift`, small commits (one logical change each), open a PR.
  **Do not merge it; Yassin merges.**
- README: how to run, how data is generated, how it deploys, what is illustrative.
- Describe every change in its PR: what changed, why, how to verify, what is next.

## 14. Acceptance checklist (the site is done when all of these are true)

Look
- [ ] Side by side with the Figma frames at 1440 and 390, spacing, type and colour match.
- [ ] Side by side with ethiack.com hero: tabs, rail, headline position, photo treatment, pill nav read as the same
      design language.
- [ ] Accent and background tokens are the single decided set (section 2); no stray hex in components.

Motion
- [ ] Load sequence plays once and holds; scan line, pixel band, flags, rail typing all run; none of them cover the
      headline.
- [ ] All transitions use the measured easing and times; no animation over 1400 ms except the photo fade.
- [ ] `prefers-reduced-motion` shows a complete, static page.
- [ ] Locked 60 fps scrolling on a mid laptop; the canvas pauses off-screen.

Interaction
- [ ] Pill nav fixed on every section, scroll-spy correct, works by keyboard, closes overlay on Esc on mobile.
- [ ] Tabs scroll-spy and click-scroll.
- [ ] Every chart has a Table view; every interactive element has visible hover, focus, active states.

Honesty and data
- [ ] LightGBM bold per row; recalibration callout present; one-seed footnote; safety line visible.
- [ ] No number typed by hand; illustrative content labelled.

Quality
- [ ] Lighthouse: performance 90+, accessibility 95+ on desktop. Text contrast at least 4.5:1 (muted `#7E9A94` on
      `#050F0E` is about 6:1; recheck after the token swap).
- [ ] Works in Chrome, Safari, Firefox, and at 390px with no horizontal scroll.
- [ ] README is up to date.

## 15. Known gaps (do these first, they are unknown)

1. Watch and screen-record ethiack.com's hero and read the real durations of the scan and pixel effect; update 6.1 to
   6.3 with the measured values.
2. Measure Ethiack's h1, nav pill and rail at 1440 wide and fix the `clamp()` values in section 3.
3. `results/error_analysis.csv` and the embedding-map data are not in the repo yet; the "Four challenge buckets" panel,
   the map and the Explorer's sample verdicts stay placeholders until they exist.
4. Win64 toggle states are not drawn in Figma: same layout, other numbers.
5. Mobile Explorer is not designed.
