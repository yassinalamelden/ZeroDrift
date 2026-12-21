## 2026-12-21 19:10 · Claude Code (sonnet) · Demo website design in Figma (Home, Explorer, Mobile)
- **Changed:** Figma file XRST3vEBa8151AXNiZPSFO, page "Site": Tokens collection (color/space/radius), 10+ text styles, 8 components, Desktop/Home (10 sections), Desktop/Explorer, Mobile/Home, handoff note. No repo files touched.
- **Why:** Moamen implements the site from this design; direction A (dark green terminal, Ethiack-style hero) chosen by Nour after Mobbin research
- **Verify:** every number on the frames checked against results/*.csv (headline table, weekly Dot_Net, drift_horizon, continual_compare CIs, findings.md); screenshots reviewed per section for clipping and overlap
- **Next:** Nour reviews the frames. Moamen: results/error_analysis.csv and embedding_map are not in the repo, so the challenge buckets and the map/explorer data are placeholders; Win64 toggle states are not drawn; no Lighthouse/contrast tool run, only visual checks

## 2026-12-21 20:10 · Claude Code (sonnet-5-5) · Hero redesign to Ethiack skyline reference (Figma only)
- **Changed:** Figma only. Desktop/Home Hero (5:15) rebuilt as a skyline scene (17:296) with file tabs, scan band, flag boxes, real weekly console rail, bottom pill nav, safety line. Mobile/Home Hero (11:171) rebuilt the same way (18:296). Handoff note 14:296 gained a hero section. No repo code touched.
- **Why:** Nour picked the Ethiack "AI Offensive Security. Proven, Continuous." hero (Mobbin abe6c9ed) as the exact reference.
- **Verify:** Screenshots of both heroes. Desktop checked before the last small fix (stats row width + bottom fade); mobile flag lift not re-rendered.
- **Next:** Moamen builds the scan sweep and per-building hover verdicts. Skyline is drawn rectangles, not a photo; flag probabilities are illustrative.

## 2026-12-21 20:40 · Claude Code (sonnet-5-5) · Hero skyline photo (Figma only)
- **Changed:** Figma only. Desktop hero 17:296 and mobile hero 18:296: drawn buildings replaced by an AI-generated night-tower photo (layer "Skyline photo"); scan band, flags, tabs, rail kept. Handoff note text updated. Used Figma AI credits (1 image).
- **Why:** Nour wants the hero to look like the Ethiack reference, realistic not drawn.
- **Verify:** Screenshots of both hero scenes after the swap.
- **Next:** Moamen exports the photo from Figma before the link expires (7 days). Flag probabilities remain illustrative.

## 2026-12-21 21:10 · Claude Code (sonnet-5-5) · Website build spec for Moamen
- **Changed:** Added docs/WEBSITE_SPEC.md (tokens, type, placement, hero effects, bottom pill nav, scroll/hover/motion rules, honesty rules, stack, acceptance checklist). Nothing committed.
- **Why:** Nour asked for one hand-off file so the coded site matches the Ethiack reference in look, animation and placement.
- **Verify:** Fonts, colours (#5EFF88 accent, #0B191B bg), easing cubic-bezier(0.23,1,0.32,1), transition times and Nuxt/sticky technique read from the live ethiack.com in Chrome at 790px wide. Animation timings are inferred, not measured.
- **Next:** Moamen records ethiack.com hero to measure real scan/pixel timings and re-measures h1/nav/rail at 1440 (spec section 15). Nour decides the token swap (spec section 2).

## 2026-12-21 21:35 · Claude Code (sonnet-5-5) · Figma tokens switched to Ethiack values
- **Changed:** Figma Tokens: bg #0B191B, panel #112529, accent-zerodrift #5EFF88, accent-dim #173B2B (derived), text #FFFFFF; 6 unbound hardcoded paints recolored; pixel-band/flag/tab opacities re-applied (a token change resets paint opacity on bound fills). docs/WEBSITE_SPEC.md section 2 updated.
- **Why:** Nour approved matching the Ethiack reference exactly.
- **Verify:** Screenshots of Desktop hero and Continual section after the change; band subtle again.
- **Next:** Moamen uses the table in spec section 2. Mobile frame and Explorer not re-screenshotted after the token change; Nour to glance at them.
