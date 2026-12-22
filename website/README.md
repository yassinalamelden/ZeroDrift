# ZeroDrift final website

The public site of the project: the story page (problem, results, drift over a year, how models age, continual
learning, the embedding map, where it fails, team) and the Explorer (real files, the model's verdict, its 8 nearest
training files, LightGBM's score, a what-if slider). It follows the Figma file and [docs/WEBSITE_SPEC.md](../docs/WEBSITE_SPEC.md).

Next.js (static export), TypeScript, Tailwind CSS v4 and `motion`. No server: it deploys to GitHub Pages.

## Run it

```bash
cd website
npm install
npm run dev            # http://localhost:3000
npm run build          # static site in website/out/
npm run check          # after a build: fails if the story page shows a number that is not in site.json
```

## Where the numbers come from

Nothing on the page is typed by hand. `scripts/build_site_data.py` (from the repository root) writes three files:

| File | What | Built from |
|---|---|---|
| `public/data/site.json` | every number on the story page, and the three files on the hero photo | `results/*.csv` through `app/web/site_data.py` |
| `public/data/map.json` | the UMAP map, about 22,000 points | `results/embedding_map/` |
| `public/data/explorer.json` | 455 real test and challenge files with their verdicts, neighbours and LightGBM scores, the sample lists, and the what-if curve | the ZeroDrift checkpoint and the LightGBM scores |

```bash
python -m scripts.build_site_data        # needs the checkpoint and data, like python -m app.web.server
```

The JSON files are committed, because the model and data files are not in the repository. `tests/test_site_json.py`
fails if `site.json` no longer matches the CSVs, and `npm run check` fails if a number on the built page is not in
`site.json`.

## Live demo vs this site

This site is static, so the Explorer shows files scored when the site was built. A file opened from the map that is
not in the saved set shows what the map knows (score, verdict, week); its neighbours and LightGBM score are in the live
demo. Scoring your own EMBER2024 feature record and the log viewer also need the live demo: `python -m app.web.server`.

## Deploy

`.github/workflows/website.yml` builds the site on every push to `main` that touches `website/`, runs the number check,
and publishes it on GitHub Pages at `https://<owner>.github.io/ZeroDrift/`. One-time setup by the repository owner:
Settings > Pages > Build and deployment > Source: **GitHub Actions**.

## What is illustrative

The skyline photo is an illustration. The boxes on it are real challenge files, with both models' real scores.
Everything else is data.

## Design

Dark teal background, one green accent, orange for LightGBM, red only for missed malware and false alarms. A theme
button switches to a light theme (the hero stays dark). Fonts are Space Grotesk and JetBrains Mono, self-hosted
(SIL Open Font License, in `app/fonts/`). Responsive at 375, 768 and 1440 px, 44 px touch targets, and reduced motion
turns every animation off. Every chart has a table view.
