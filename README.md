<div align="center">

# 🛡️ ZeroDrift: Malware Drifts. Detectors Have to Keep Up.

![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-F2A65A?style=for-the-badge&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js_15-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white)

[![Website](https://github.com/yassinalamelden/ZeroDrift/actions/workflows/website.yml/badge.svg)](https://github.com/yassinalamelden/ZeroDrift/actions/workflows/website.yml)
![Dataset](https://img.shields.io/badge/dataset-EMBER2024-0b191b)
![Tests](https://img.shields.io/badge/tests-199-0b191b)
![Safety](https://img.shields.io/badge/malware_downloaded-0_files-0b191b)

> **Can a neural network catch malware that every antivirus missed, and keep catching it as malware changes over time?**
>
> **Live site: [yassinalamelden.github.io/ZeroDrift](https://yassinalamelden.github.io/ZeroDrift/)** · [Report (PDF)](report/ZeroDrift_Report.pdf) · [Documentation](docs/README.md)

</div>

ZeroDrift is a neural malware detector and a study of how detectors age. We train it on 48 weeks of
[EMBER2024](https://github.com/FutureComputing4AI/EMBER2024) feature vectors, test it on the 12 weeks
that follow and on 829 .NET and 814 Win64 files that **no antivirus detected when they were first
scanned**, and compare it with LightGBM on exactly the same files. Then we freeze an old model, watch
it age over a year, and measure how much a few new labels repair.

**The short answer:** LightGBM still wins. Both models age, and ageing shows up as false alarms. The
cheapest repair is to re-set the threshold.

<p align="center">
  <img src="docs/images/demo.gif" width="860" alt="The Explorer: opening a real file ZeroDrift missed, its score against the threshold, and the what-if slider">
</p>

---

## 🔑 Key Findings

| | Finding | Number |
|---|---|---|
| 🥇 | **LightGBM wins every row of the main table**, on both file types | .NET TPR at 1% FPR: 95.6% against 90.9% |
| 📉 | **Old models hold up for about three months, then false alarms jump** | ZeroDrift: 1.6% in weeks 17-28, 5.4% in weeks 29-40 |
| 🎚️ | **Re-setting the threshold alone repairs most of the false alarms** | 5.0% down to 1.5%, no retraining |
| 🏷️ | **A few new labels add detection** | +2.9 points of TPR (95% CI 1.9 to 4.0) with 5% of each 4-week block labelled |
| 🕳️ | **Most of the evasive files it misses look like clean software to it** | 129 of 215 land among clean files on the map |

TPR is the share of malware caught. FPR is the share of clean files wrongly flagged.

---

## 🚀 Features

### 🧠 Detection
- **Residual MLP** with 2.80 million parameters over 2,568 pre-extracted features, with a 128-number embedding for every file
- **LightGBM baseline** trained on the same weeks with the published EMBER2024 settings, plus the official published model as a data check
- **Splits by time, never at random:** train on weeks 1-48, validate on 49-52, test on 53-64

### ⏳ Drift
- **A year-long ageing test:** the same models trained on weeks 1-12 or 37-48, scored up to week 64
- **Continual updates:** nine experiment arms (controls included), four training budgets, three seeds, block bootstrap intervals and Holm-adjusted tests
- **A drift-cause study:** replaces feature groups one at a time to see which ones drive the new false alarms

### 🔍 Explainability
- **Nearest training files** in the embedding for any test or challenge file
- **UMAP map** of 21,829 files, with every missed challenge file marked
- **Error analysis** of the challenge set by antivirus detections, signature, family and date

### 🖥️ Interfaces
- **[Public website](https://yassinalamelden.github.io/ZeroDrift/):** the story and an Explorer with 455 real files, light and dark themes
- **Live web demo:** the same pages with the model running, plus `/logs` for Zeek and Wi-Fi logs
- **Gradio demo:** one page to pick a file or paste a feature record

### 📡 Beyond files: Wi-Fi
- A second model on **802.11 frames** (WPA3 Attacks Dataset, 11 attacks). The neural network still flags every flooding attack it never saw in training: [report/wifi.md](report/wifi.md)

---

## 📸 Screenshots

<p align="center"><img src="docs/images/home.jpg" width="900" alt="ZeroDrift home page: headline over a night skyline, a console with weekly results, and boxes on three real challenge files"></p>

| Drift over the test weeks | Before and after updating |
|---|---|
| *Weekly detection on .NET. Both models dip at week 59* | *The callout says it: most of the false-alarm drop is recalibration* |
| ![Drift chart](docs/images/drift.jpg) | ![Continual updates](docs/images/continual.jpg) |

| Explorer | Embedding map |
|---|---|
| *A real test file that ZeroDrift missed at 0.82, just under its 0.85 threshold* | *21,829 real files. Red rings are missed malware or false alarms* |
| ![Explorer](docs/images/explorer.jpg) | ![UMAP map](docs/images/map.jpg) |

| Network logs (`/logs`) | Light theme |
|---|---|
| *A constructed Zeek sample: a port scan, failed lookups and one flagged download* | *The results table. LightGBM is bold because it wins* |
| ![Log viewer](docs/images/logs.jpg) | ![Light theme](docs/images/light.jpg) |

---

## 📊 Results

Test weeks 53-64. Both models are trained on weeks 1-48. The better value of each pair is bold.

| Test metric | .NET: ZeroDrift | .NET: LightGBM | Win64: ZeroDrift | Win64: LightGBM |
|---|---|---|---|---|
| TPR at 1% FPR | 0.9094 | **0.9562** | 0.9684 | **0.9808** |
| TPR at 0.1% FPR | 0.6300 | **0.8442** | 0.8921 | **0.9131** |
| ROC-AUC | 0.9956 | **0.9979** | 0.9975 | **0.9987** |
| Challenge malware detected | 0.7407 | **0.8118** | 0.4410 | **0.5258** |

**How the models age** (.NET, trained on weeks 1-12 only, threshold fixed at 1% FPR on validation):

| Test weeks | ZeroDrift: TPR at 1% FPR | LightGBM: TPR at 1% FPR | ZeroDrift: false alarms | LightGBM: false alarms |
|---|---|---|---|---|
| 17-28 | 0.9372 | **0.9630** | **1.6%** | 1.7% |
| 29-40 | **0.7420** | 0.7335 | **5.4%** | 6.3% |
| 41-52 | 0.7633 | **0.8063** | **5.2%** | 5.9% |
| 53-64 | 0.8459 | **0.8811** | **3.9%** | 4.5% |

**What repairs it** (the old ZeroDrift on .NET weeks 33-64, after the week-31 shock):

| Strategy | Labels per 4-week block | TPR at 1% FPR | False alarms |
|---|---|---|---|
| Frozen | none | 78.6% | 5.0% |
| Threshold only | 2.5% | 78.6% | 1.5% |
| Threshold + fine-tuning on a random 2.5% | 5% | 81.5% | 1.3% |
| Threshold + fine-tuning on an uncertain 10% | 12.5% | 88.7% | 1.6% |
| LightGBM refitted on the same random 2.5% | 5% | 86.0% | 1.7% |

The main results are one run with one seed, so small differences are not meaningful. Every table comes
from a CSV in [results/](results/). The write-ups are [the model](report/model.md),
[the analysis](report/analysis.md) and [Wi-Fi](report/wifi.md).

---

## 🏗️ Architecture

```
EMBER2024 archives (pre-extracted JSON features, no program files)
│
▼
scripts/download_data.py ────────► 2,568 numbers per file, one array per split
│
├─── LightGBM (raw numbers) ───────────────────────────┐
│                                                       │
▼                                                       │
Signed log, standardize, clip (fitted on weeks 1-48)    │
│                                                       │
▼                                                       │
ZeroDrift: linear 512, residual blocks                  │
512 > 512 > 256 > 128, 2.80 M parameters                │
│                                                       │
├─── Score (one logit) ─────────────┐                   │
│                                   ▼                   ▼
│                    eval/evaluate.py: one evaluation for both models
│                    threshold = 1% FPR on validation weeks 49-52
│
└─── Embedding (128 numbers) ──────► nearest files, UMAP map, error analysis

An old model (weeks 1-12) ─────────► drift over a year, continual updates, drift cause

results/*.csv ─────────────────────► report, figures, demos and website
```

Design decisions, module by module: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Intended use and limits: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

### Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Models | PyTorch, LightGBM | ZeroDrift, the baseline and the Wi-Fi models |
| Features | thrember (the EMBER2024 library) | Turns published records into 2,568 numbers |
| Data and metrics | NumPy, Polars, scikit-learn, SciPy | Arrays, CSVs, ROC metrics, statistics |
| Analysis | umap-learn, Matplotlib | Embedding map and report figures |
| Live demos | FastAPI + plain JavaScript, Gradio | Pages that run the model |
| Website | Next.js 15, TypeScript, Tailwind CSS 4 | Static export on GitHub Pages |
| Automation | GitHub Actions, pytest | Website build and deploy, 199 tests |

---

## 🛠️ Installation and Setup

**Prerequisites:** Python 3.10 or newer (tested with 3.11). A GPU is optional: we trained on a laptop RTX 4050 with 6 GB.

**1. Clone and install**

```bash
git clone https://github.com/yassinalamelden/ZeroDrift.git
cd ZeroDrift
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m utils.config                              # prints the config and confirms imports work
```

On Windows, install the CUDA build of PyTorch first to train on the GPU: see [pytorch.org](https://pytorch.org/get-started/locally/).

**2. Build the data**

```bash
python -m scripts.download_data --limit 50   # quick check: 50 rows per week
python -m scripts.download_data              # the full .NET data
python -m scripts.download_data --set data.file_type=Win64
```

| Subset | Download | Arrays | Weeks 1-52 / 53-64 | Challenge files |
|---|---|---|---|---|
| .NET (`Dot_Net`) | 1.2 GB | 3.3 GB | 260,000 / 59,953 | 829 |
| Win64 | 7.0 GB | 6.6 GB | 520,000 / 119,993 | 814 |

**3. Train and score**

```bash
python -m train.train_lgbm                   # the baseline
python -m train.train_zerodrift              # ZeroDrift: about 1.5 minutes on our laptop GPU
```

**4. Open a demo**

```bash
python -m app.web.server                     # story, explorer and logs: http://127.0.0.1:8000
python -m app.demo                           # Gradio: http://127.0.0.1:7860
```

The demos need `checkpoints/Dot_Net/zerodrift.pt`, which step 3 creates. Checkpoints and data stay out of git.

**5. Run the tests**

```bash
python -m pytest
```

<details>
<summary><b>Kaggle, Colab and Codespaces</b></summary>

```python
!git clone https://github.com/yassinalamelden/ZeroDrift.git
%cd ZeroDrift
!pip install -q -r requirements.txt
from utils.config import load_config
cfg = load_config()             # also sets all random seeds
```

GitHub Codespaces works for editing and quick CPU checks: **Code > Codespaces > Create codespace on main**, then `pip install -r requirements.txt`. Train on Kaggle or a local GPU, not in the codespace.

</details>

---

## 🔌 API Reference

The live web demo has interactive API docs at `/api/docs`. The main endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/info` | Model, threshold, file counts and main results |
| GET | `/api/samples?kind=missed malware` | A list of real files of one kind |
| GET | `/api/file/{split}/{row}` | One file: score, decision, 8 nearest training files, LightGBM |
| GET | `/api/search?q=heracles` | Find files by SHA-256 or family |
| GET | `/api/whatif?fpr=0.02` | What a different false-alarm rate would catch |
| POST | `/api/record` | Score one EMBER2024 feature record |
| POST | `/api/logs` | Upload Zeek or Wi-Fi logs |

```bash
curl "http://127.0.0.1:8000/api/whatif?fpr=0.02"
```

```json
{"fpr": 0.02, "threshold": 0.689, "test_tpr": 0.959, "test_fpr": 0.023, "challenge_detection": 0.794}
```

Numbers are rounded here. All endpoints, with their fields and errors: [docs/API.md](docs/API.md).

---

## 🔁 Reproduce the Results

```bash
python -m data.report                    # class balance and families per week
python -m train.train_lgbm --official    # score the published EMBER2024 model
python -m train.drift_horizon            # how the models age over a year (about 17 minutes)
python -m train.continual                # continual updates
python -m eval.continual_stats           # their statistics
python -m eval.drift_cause               # why false alarms jump after week 31
python -m eval.embeddings                # family test and UMAP map
python -m eval.error_analysis            # which challenge files are missed
python -m eval.plots                     # every figure of the report
python -m scripts.build_site_data        # the website's data
```

Seeds are fixed in [configs/config.yaml](configs/config.yaml). Change any setting for one run with `--set`.
Which command writes which file, and which table uses it: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## 📁 Project Structure

```
configs/     every setting of every experiment
scripts/     download and vectorize EMBER2024, website data, sample logs
data/        loading, time splits, scaling, data report, Wi-Fi data
models/      the ZeroDrift network, the Wi-Fi network, checkpoints
train/       LightGBM, ZeroDrift, drift over a year, continual updates, Wi-Fi
eval/        shared evaluation, embeddings, error analysis, drift cause, statistics, figures
app/         Gradio demo and the live web demo (story, explorer, logs)
website/     the public website: Next.js, exported to GitHub Pages
results/     every score as CSV; all tables and figures are built from these
report/      the full report, its sections and figures
docs/        architecture, model card, reproduction guide, API
tests/       199 tests: python -m pytest
```

---

## 🔒 Safety

- **We never download or run malware.** EMBER2024 publishes numbers that were already extracted from each file, and we work only with those numbers. We never download the EMBER2024-capa dataset.
- **The demos never accept a program file.** They take feature records and text logs only.
- **Logs stay private.** MAC and IP addresses are replaced by keyed hashes as a log is read, and uploads are kept in memory only.

## ⚠️ Limitations

- **ZeroDrift does not beat LightGBM.** For a detector in production, start from LightGBM.
- **One seed for the main results.** The continual-update study uses three.
- **LightGBM was not tuned**, while ZeroDrift had six tuning runs, so the real gap may be wider.
- **The drift, update and error studies cover .NET only.**
- **The cause of the week-31 jump is a lead, not a proof.** It explains about 15% of the jump and was found on the same weeks it was measured on.
- **The Wi-Fi results come from one lab** with four client stations.

Read the [model card](docs/MODEL_CARD.md) before relying on a result.

---

## 👥 Team

| Member | Role | Built |
|---|---|---|
| **Yassin Mahmoud Alam Elden** | Team lead, main model | Data pipeline, shared evaluation, LightGBM baseline, ZeroDrift, drift over a year, report, Wi-Fi models and log viewer |
| **Nour Atef** | Baselines and robustness | Continual-update study and its statistics, drift-cause analysis, website design and spec |
| **Moamen Fouad** | Data, evaluation and demo | Data report, embedding and error analysis, Gradio demo, live web demo, public website |

Deep Learning course project, CSE Department, Egypt-Japan University of Science and Technology (E-JUST), December 2026.

<details>
<summary><b>How we work together</b></summary>

- One branch per task (`feat/wp3-training`, `docs/report-model`), one pull request into `main`, one teammate reviews.
- Every run loads `configs/config.yaml` through `utils.config.load_config()`, so seeds are always fixed.
- Every run writes its metrics into `results/` with `utils.results.log_metrics()`. Never tune on test or challenge data.
- Checkpoints and data go to the shared Google Drive or Kaggle datasets, not git.

</details>

## 🙏 Credits

- **EMBER2024** dataset, features and official models: [Joyce et al., KDD 2025](https://arxiv.org/abs/2506.05074) · [dataset](https://huggingface.co/datasets/joyce8/EMBER2024) · [code](https://github.com/FutureComputing4AI/EMBER2024)
- **Network design:** [Revisiting Deep Learning Models for Tabular Data](https://arxiv.org/abs/2106.11959), Gorishniy et al., NeurIPS 2021
- **LightGBM:** [Ke et al., NeurIPS 2017](https://github.com/microsoft/LightGBM) · **UMAP:** [McInnes et al., 2018](https://arxiv.org/abs/1802.03426)
- **WPA3 Attacks Dataset:** Halbouni, Ong and Leow, Mendeley Data, [doi:10.17632/cxx5t5nw7z.3](https://doi.org/10.17632/cxx5t5nw7z.3), CC BY 4.0
- **Background:** [SEED](https://arxiv.org/abs/2605.24903), semi-supervised continual malware detection · [concept drift detection in malware models](https://arxiv.org/abs/2608.13465)
- **Fonts:** Space Grotesk and JetBrains Mono, SIL Open Font License

## 📄 License

A course project. This repository does not declare an open-source licence yet. Datasets, models and fonts keep their own licences.
