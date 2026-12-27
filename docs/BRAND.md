# ZeroDrift identity

The logo, colours and type of the project, and how they are rolled out to both websites. The design source is the
Figma file **ZeroDrift Brand Identity** (pages 01 Concepts, 02 Logo, 03 Colour, 04 Website); this file and the
stylesheets follow it.

![The ZeroDrift logo on dark and light, and the main colours](brand/logo-board.png)

Screenshots of both websites with the new identity are in [brand/](brand/).

## Why a new identity

The first websites used a green square as the logo and colours measured from another company's site
(`docs/WEBSITE_SPEC.md`, section 2). A project about detecting malware needs its own look, one that says what the
project is about, not a copy of someone else's.

Research before designing:
- Security logos lean on shields, padlocks and fingerprints. We avoid all three.
- Strong technical identities use one geometric mark that also drives the rest of the system (keylines, icons,
  charts).
- Current product palettes for dark interfaces use a calm near-black base, one bright accent, and a separate warm
  colour kept for alerts.

## The logo: the shifted Z

![mark](../app/web/static/img/brand/mark-dark.svg)

A Z built from two time windows, which is what the project measures:
- **Top stroke:** the weeks the model was trained on.
- **Bottom stroke:** the weeks it meets later. It sits 12 units to the right of the top one: the data has shifted.
- **Violet step between them:** the drift. ZeroDrift's job is to catch what happens in that step.

Three directions were drawn (page 01 Concepts): the shifted Z, an open zero ring with an escaping point, and a grid
of points with one ringed. The ring read as a loading spinner and the grid turned to noise at 16 px, so the Z was
refined (four variants) and the boldest shift was kept.

**Files** (`app/web/static/img/brand/`, copied to `website/public/img/brand/`):

| File | Use |
|---|---|
| `mark-dark.svg` | Mark on dark backgrounds (mint strokes, violet step) |
| `mark-light.svg` | Mark on light backgrounds |
| `mark-mono.svg` | One colour: print, stamps, embossing |
| `app-icon.svg` | Favicon and app icon: the dark mark on an ink rounded square (also `img/favicon.svg`) |
| `lockup-dark.svg`, `lockup-light.svg` | Mark and the word ZeroDrift, text outlined (Space Grotesk Bold, -2% tracking) |

**Rules:**
- Minimum size: mark 16 px, lockup 96 px wide.
- Clear space: one stroke width (the height of the violet step) on every side.
- Keep the step violet and the strokes mint (or all one colour in mono). Do not rotate the mark, outline it, add
  effects, or put it in a shield.
- In the site navigation the mark is drawn by CSS (`.brand i`, an inline SVG), next to the word in Space Grotesk
  Medium, the heaviest weight the sites load.

## Colour

A calm ink base, one bright accent for what stays stable (**Zero Mint**), a second for what moves (**Drift
Violet**), and coral only for flagged files. In Figma these are the variables in the collection `ZeroDrift/Color`,
modes Dark and Light; each has the CSS variable name as its code syntax.

| Token | Dark | Light | Role |
|---|---|---|---|
| `--bg` | `#0B111C` | `#F6F8FB` | Page background |
| `--bg-deep` | `#070B12` | `#EDF1F7` | Deepest layer |
| `--panel` | `#111A29` | `#FFFFFF` | Cards and panels |
| `--panel-2` | `#172235` | `#EEF2F8` | Nested panels |
| `--line` | `#1E2B42` | `#DDE3EE` | Dividers |
| `--line-2` | `#2B3C5A` | `#C5CFDF` | Strong borders, scrollbar |
| `--text` | `#F4F7FB` | `#0B111C` | Headings |
| `--text-2` | `#D5DDEA` | `#1F2A3D` | Body |
| `--muted` | `#8796AE` | `#56627A` | Captions, labels |
| `--accent` (Zero Mint) | `#2EF2C4` | `#00785F` | Links, focus, the mark |
| `--violet` (Drift Violet) | `#A99CFF` | `#5B47E0` | The drift: highlights, the step in the mark |
| `--accent-fill` / `--on-accent` | `#2EF2C4` / `#04140F` | `#00785F` / `#FFFFFF` | Primary button |
| `--danger` (Flag Coral) | `#FF6B78` | `#C8243A` | Flagged, malware, errors |
| `--lgbm` | `#CF8526` | `#9A5600` | LightGBM, warnings |
| `--series-zd` | `#14B08C` | `#00876B` | ZeroDrift in charts |
| `--grey-bar` | `#6B7A94` | `#94A0B5` | Other series |

**Checks:**
- Every text colour (text, text-2, muted, accent, violet, danger, lgbm) has at least 4.5:1 contrast (WCAG AA) on
  `--bg` and on `--panel`, in both modes. The lowest is light `--lgbm` on `--bg`, 5.3:1.
- The chart pair ZeroDrift / LightGBM passes the colour-blind checks in both modes (worst ΔE 12.0 dark, 10.4 light;
  the target is 8). Dark charts use the deeper `#14B08C` / `#CF8526` instead of the bright accents, because bright
  marks above lightness 0.70 look heavier than they are on a dark background.
- The hero section keeps the dark tokens in light mode, as before.

## Type

Unchanged: **Space Grotesk** (300, 400, 500) for headings and body, **JetBrains Mono** (400, 500, 700) for labels,
numbers and code. Both are open licence fonts, served from `static/fonts/` and `website/app/fonts`.

## Rollout plan

The identity reaches both sites without changing their HTML or components, because both read every colour from the
same token names and draw the logo with one CSS rule.

| Step | Where | Status |
|---|---|---|
| 1. Design: concepts, logo, palette as variables, site boards | Figma file | Done |
| 2. Logo files and favicon | `app/web/static/img/`, `website/public/img/` | Done |
| 3. Tokens: dark, light and the dark hero block | `app/web/static/css/site.css`, `website/app/globals.css` | Done |
| 4. Logo in the navigation and menus (`.brand i`) | both stylesheets | Done |
| 5. Hard-coded colours: embedding map, hero glitch, theme colour | `static/js/map.js`, `home.js`, `website/lib/map.ts`, `components/Hero.tsx`, `app/layout.tsx` | Done |
| 6. Spec points here instead of the old colour table | `docs/WEBSITE_SPEC.md` | Done |
| 7. Check every page, dark and light, desktop and phone; run the tests and the Next.js build | both sites | Done before review |
| 8. Report and slides: lockup on the title page and slide master | `report/`, Nour's slides | To do, after this is reviewed |

**What is not changed:** page layouts, components, copy, the hero photo, and the eight family colours of the
embedding map (only the ones that were brand colours were replaced).
