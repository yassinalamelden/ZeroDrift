# ZeroDrift

**Deep learning for detecting evasive and zero-day malware under concept drift.**
Deep Learning course project, CSE Department, E-JUST, December 2026.

> Can a neural network catch malware that every antivirus missed, and keep catching it as malware changes over time?

We train a neural encoder on one year of [EMBER2024](https://github.com/FutureComputing4AI/EMBER2024) feature vectors, test it on the following 12 weeks and on the 6,315-sample challenge set, then make it more robust with supervised contrastive learning on malware families and continual updates with a small label budget. The number to beat is the official LightGBM baseline.

**Safe by design:** we only use pre-extracted numeric features. No binaries are downloaded or executed, and we never download the EMBER2024-capa dataset.

## Team

| Member | Role | Work packages |
|---|---|---|
| Yassin Mahmoud Alam Elden | Lead, main model | WP3, repo, report editing |
| Nour Atef | Baselines + robustness | WP2 (LightGBM), WP4, slides |
| Moamen Fouad | Data, evaluation, demo | WP1, WP2 (evaluate.py), WP5, WP6 |

## Repo layout

```
configs/config.yaml   all hyperparameters (one file, override by copying)
utils/                seed.py (fixed seeds), config.py, results.py (metrics -> CSV)
scripts/              download_data.py (thrember download + vectorize)
data/                 WP1 loader + preprocessing code (arrays in data/raw/, git-ignored)
models/               WP3 residual MLP encoder, heads, FT-Transformer (stretch)
train/                training scripts: LightGBM, ZeroDrift, SupCon, continual loop
eval/                 shared evaluate.py, plots
app/                  Gradio demo
report/               report, slides, figures/
results/              metrics CSVs (tracked) -> report tables
notebooks/            exploration only; move reusable code into the folders above
```

## Setup

Local (Python 3.10+):

```bash
git clone https://github.com/yassinalamelden/ZeroDrift.git
cd ZeroDrift
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m utils.config          # prints the config and confirms imports work
```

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
python -m scripts.download_data   # .NET first (set data.file_type in config), then Win64 + challenge
```

| Subset | Size |
|---|---|
| .NET train / test | 1.8 GB / 425 MB |
| Win64 train / test | 12.9 GB / 2.5 GB |
| Challenge | 126 MB |

Split rule: train weeks 1-48, validate on weeks 49-52, test on the 12 test weeks. Never tune on test or challenge data.

## Metrics

Primary: TPR at 1% and 0.1% FPR. Secondary: ROC-AUC, per-week F1, AUT, challenge-set detection rate at the 1% FPR threshold.

## Working together

- Branch per work package (`wp1-data`, `wp3-model`, ...), open a PR into `main`, one teammate reviews.
- Every run loads `configs/config.yaml` through `utils.config.load_config()` so seeds are always fixed.
- Every run writes its metrics with `utils.results.log_metrics()` into `results/`.
- Checkpoints and data go to the shared Google Drive / Kaggle datasets, not git.

## Key handoffs

| Day | From -> To | What |
|---|---|---|
| 3 | Moamen -> all | Data loader works on .NET |
| 4 | Moamen -> all | evaluate.py + baseline number to beat |
| 6 | Yassin -> Nour | Early ZeroDrift checkpoint |
| 11 | Yassin + Nour -> Moamen | All final models for evaluation |

## References

- EMBER2024 paper (KDD 2025): https://arxiv.org/abs/2506.05074
- EMBER2024 dataset: https://huggingface.co/datasets/joyce8/EMBER2024
- SEED, semi-supervised continual malware detection: https://arxiv.org/abs/2605.24903
- Drift-Resilient BCE: https://arxiv.org/abs/2308.10821
- Concept drift detection in malware models: https://arxiv.org/abs/2608.13465
- FT-Transformer: https://arxiv.org/abs/2106.11959
- Supervised Contrastive Learning: https://arxiv.org/abs/2004.11362
