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
