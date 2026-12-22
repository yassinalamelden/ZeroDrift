# ZeroDrift

**Deep learning for detecting evasive and zero-day malware under concept drift.**
Deep Learning course project, CSE Department, E-JUST, December 2026.

> Can a neural network catch malware that every antivirus missed, and keep catching it as malware changes over time?

We train a neural network on 48 weeks of [EMBER2024](https://github.com/FutureComputing4AI/EMBER2024) feature vectors and test it on 12 later weeks and on the challenge set, malware that no antivirus product detected at first. The model to beat is LightGBM. After the week 31 shock, updating on a random 2.5% training slice of each 4-week block (plus a calibration slice) catches 2.9 more points of malware at 1% FPR than the frozen model (95% CI 1.9 to 4.0, weeks 33-64). Clean-file false alarms fall from 5.0% (frozen) to 1.3% (random updates), but re-setting the threshold alone already gives 1.5%, so most of that drop is recalibration, not learning. Uncertainty sampling and a one-block label delay do not clearly matter once the four primary tests are adjusted together (Holm over 4-week block tests). A drift-cause test on the old detector finds a partial in-sample lead: neutralizing five import columns removes 15% of the false-alarm jump. See `results/continual_summary.csv` and `results/drift_cause/findings.md`.

**Safe by design:** we only use pre-extracted numeric features. No binaries are downloaded or executed, and we never download the EMBER2024-capa dataset.

## Results

Test weeks 53-64. Both models are trained on weeks 1-48. The full tables are in [results/](results/), and the model is described in [report/model.md](report/model.md). Read the full report: [PDF](report/ZeroDrift_Report.pdf).

| Test metric | .NET: ZeroDrift | .NET: LightGBM | Win64: ZeroDrift | Win64: LightGBM |
|---|---|---|---|---|
| TPR at 1% FPR | 0.9094 | **0.9562** | 0.9684 | **0.9808** |
| TPR at 0.1% FPR | 0.6300 | **0.8442** | 0.8921 | **0.9131** |
| ROC-AUC | 0.9956 | **0.9979** | 0.9975 | **0.9987** |
| Challenge malware detected | 0.7407 | **0.8118** | 0.4410 | **0.5258** |

ZeroDrift comes close to LightGBM on Win64 but does not beat it. Neither model shows a steady decline over the 12 test weeks. Each number comes from one run with one seed.

Over a longer period they do age. Trained on .NET weeks 1-12 only, both models hold up for about three months, then raise up to 5-6% false alarms instead of 1%. See [how the models age](report/model.md#how-the-models-age-over-a-year).

The .NET challenge files that ZeroDrift misses land among clean training files in its embedding, and two thirds of them are missed by LightGBM too. Signed files and files that many antivirus engines detect today are the hardest. See [the error analysis](report/analysis.md#which-challenge-files-are-missed).

## Team

| Member | Role | Work packages |
|---|---|---|
| Yassin Mahmoud Alam Elden | Lead, main model | WP3, repo, report editing |
| Nour Atef | Baselines + robustness | WP2 (LightGBM), WP4, slides |
| Moamen Fouad | Data, evaluation, demo | WP1, WP2 (evaluate.py), WP5, WP6 |

## Repo layout

```
configs/config.yaml   all settings (change one for a single run with --set)
utils/                fixed seeds, config, metrics to CSV, progress display
scripts/              download_data.py (download + vectorize)
data/                 WP1 loader, preprocessing and data report (zips in data/raw/, arrays in data/processed/, git-ignored)
models/               WP3 residual MLP encoder, heads, checkpoints
train/                training scripts: LightGBM, ZeroDrift
eval/                 evaluate.py, shared by every model, plots.py (figures), embeddings.py and error_analysis.py (WP5)
app/                  Gradio demo (python -m app.demo) and the live web demo (python -m app.web.server)
website/              final website: static Next.js export of the story page and the explorer, on GitHub Pages
report/               report sections, slides, figures/
results/              metrics CSVs (tracked) -> report tables
tests/                run with: python -m pytest
notebooks/            exploration only; move reusable code into the folders above
```

## Setup

Local (Python 3.10+, tested with 3.11):

```bash
git clone https://github.com/yassinalamelden/ZeroDrift.git
cd ZeroDrift
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m utils.config          # prints the config and confirms imports work
```

On Windows, install the CUDA build of PyTorch first to train on the GPU: see [pytorch.org](https://pytorch.org/get-started/locally/).

Kaggle / Colab (first cell):

```python
!git clone https://github.com/yassinalamelden/ZeroDrift.git
%cd ZeroDrift
!pip install -q -r requirements.txt
from utils.config import load_config
cfg = load_config()             # also sets all random seeds
```

GitHub Codespaces also works for editing and quick CPU checks: **Code -> Codespaces -> Create codespace on main**, then `pip install -r requirements.txt`. Train on Kaggle or a local GPU, not in the codespace.

## Data

```bash
python -m scripts.download_data --limit 50   # quick check: 50 rows per week
python -m scripts.download_data              # full run for data.file_type in config.yaml (Dot_Net or Win64)
python -m scripts.download_data --set data.file_type=Win64
python -m data.report                        # files per week and the most common families
```

| Subset | Download | Arrays | Train / test rows | Challenge rows |
|---|---|---|---|---|
| .NET (`Dot_Net`) | 1.2 GB | 3.3 GB | 260,000 / 59,953 | 829 |
| Win64 | 7.0 GB | 6.6 GB | 520,000 / 119,993 | 814 |

The challenge archive (32 MB) has 6,315 files of all types; we keep only those matching `data.file_type`. The published files contain repeats; we keep each file once, at its first appearance. A full run briefly needs extra space, up to the size of the largest array.

Split rule: train weeks 1-48, validate on weeks 49-52, test on the 12 test weeks. Never tune on test or challenge data.

## Train and evaluate

```bash
python -m train.train_lgbm               # our LightGBM
python -m train.train_lgbm --official    # score the published LightGBM model
python -m train.train_zerodrift          # ZeroDrift
```

Add `--set data.file_type=Win64` to run any of these on Win64. Each one scores the test weeks and the challenge set, and adds a row to `results/`. Details are in [train/README.md](train/README.md).

## Analysis and demo

```bash
python -m eval.embeddings                # family test + UMAP map of the ZeroDrift embedding
python -m eval.error_analysis            # which challenge files are missed, and why
python -m eval.plots                     # every figure of the report
python -m app.demo                       # Gradio demo at http://127.0.0.1:7860
python -m app.web.server                 # live web demo (story page, explorer, logs) at http://127.0.0.1:8000
python -m scripts.build_site_data        # data of the final website, then see website/README.md
```

These need the checkpoint in `checkpoints/<file_type>/zerodrift.pt`. Details are in [eval/README.md](eval/README.md) and [app/README.md](app/README.md).

## Metrics

Primary: TPR at 1% and 0.1% FPR. Secondary: ROC-AUC, per-week F1, AUT, challenge-set detection rate at the 1% FPR threshold.

## Working together

- One branch per task (`feat/wp3-training`, `docs/report-model`, ...), open a PR into `main`, one teammate reviews.
- Every run loads `configs/config.yaml` through `utils.config.load_config()` so seeds are always fixed.
- Every run writes its metrics with `utils.results.log_metrics()` into `results/`.
- Checkpoints and data go to the shared Google Drive / Kaggle datasets, not git.

## References

- EMBER2024 paper (KDD 2025): https://arxiv.org/abs/2506.05074
- EMBER2024 dataset: https://huggingface.co/datasets/joyce8/EMBER2024
- SEED, semi-supervised continual malware detection: https://arxiv.org/abs/2605.24903
- Concept drift detection in malware models: https://arxiv.org/abs/2608.13465
- Revisiting Deep Learning Models for Tabular Data (our encoder design): https://arxiv.org/abs/2106.11959
