# app/: WP6 Gradio demo. Owner: Moamen

```bash
python -m app.demo                       # checkpoint zerodrift of data.file_type, at http://127.0.0.1:7860
python -m app.demo --run old_window      # any checkpoint in checkpoints/<file_type>/
python -m app.demo --share               # also a temporary public link, e.g. for the presentation
```

![The demo showing a challenge file that ZeroDrift misses](screenshot.png)

Pick a test or challenge file (any file, malware, clean files, caught or missed malware, false alarms), or paste one EMBER2024 feature record (one JSON line of the dataset). The page shows:

- the malware probability and the decision at the threshold that gives 1% FPR on the validation weeks,
- the truth, family and week of the file and, for challenge files, how many antivirus engines detect it today,
- the 8 most similar training files in the 128-number embedding,
- where the file lands on the UMAP map of the training files.

Needs the arrays (`python -m scripts.download_data`) and the checkpoint. The map needs `python -m eval.embeddings`, and the antivirus counts need `python -m eval.error_analysis`; without them the page still works. A pasted record goes through the official EMBER2024 extractor, so it gets the same score as the same file in our arrays.

**Safety:** the app reads feature vectors and feature records only. It never accepts or opens a program file.

- [x] Pick a test or challenge sample, show the probability and the decision at the 1% FPR threshold
- [x] Nearest training files in embedding space, and the position on the map
- [x] Score a pasted feature record

## Option 2: web app (FastAPI)

```bash
python -m app.web.server                 # http://127.0.0.1:8000
python -m app.web.server --port 8080     # another port; --host 0.0.0.0 to open it to the network
```

A FastAPI server (`app/web/server.py`) and one page of plain HTML, CSS and JavaScript (`app/web/static/`), no build step. It reuses the model and data code of `app.demo`. Five tabs:

- **Live demo:** four example files picked by rule (the worst miss, a near miss, an evasive file that is caught, a false alarm), random miss / catch / false alarm buttons, search by sha256 or family, the verdict card, **ZeroDrift and LightGBM side by side**, a **what-if slider** for the false alarm rate (threshold, test and challenge results, and whether this file would be flagged), an interactive map (zoom, pan, hover, click a test or challenge dot to open it) with three layers, the nearest training files, and pasting a feature record.
- **Results, Drift over a year, Challenge set:** the report tables and figures.
- **About the project:** the dataset, safety, team and links.

Keyboard: **R** random, **M** miss, **C** catch, **F** false alarm. The API is described at `/api/docs`. LightGBM needs its saved scores (`python -m train.train_lgbm`); without them the page shows ZeroDrift alone.

![Option 2 showing a challenge file that ZeroDrift misses](web/screenshot.png)
