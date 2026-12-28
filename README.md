# ZeroDrift

**Deep learning for detecting evasive and zero-day malware under concept drift.**
Deep Learning course project, CSE Department, E-JUST, December 2026.

> Can a neural network catch malware that every antivirus missed, and keep catching it as malware changes over time?

**Live website: https://yassinalamelden.github.io/ZeroDrift/** · [Explorer](https://yassinalamelden.github.io/ZeroDrift/explorer/) · [Full report (PDF)](report/ZeroDrift_Report.pdf)

![The ZeroDrift website](docs/brand/website-home-dark.jpg)

---

## Contents

1. [What is malware, and why it is hard to detect](#1-what-is-malware-and-why-it-is-hard-to-detect)
2. [The paper we build on](#2-the-paper-we-build-on)
3. [What we did, in short](#3-what-we-did-in-short)
4. [Comparing the models](#4-comparing-the-models)
5. [How the models age over a year](#5-how-the-models-age-over-a-year)
6. [Keeping a detector up to date](#6-keeping-a-detector-up-to-date)
7. [What the network learned, and what it misses](#7-what-the-network-learned-and-what-it-misses)
8. [A second kind of data: Wi-Fi attacks](#8-a-second-kind-of-data-wi-fi-attacks)
9. [The website and the demos](#9-the-website-and-the-demos)
10. [Limits](#10-limits)
11. [Team](#11-team)
12. [Run it yourself](#12-run-it-yourself)
13. [References](#13-references)

---

## 1. What is malware, and why it is hard to detect

**Malware** (malicious software) is any program written to harm a computer or its user without their consent. Common
kinds:

| Kind | What it does |
|---|---|
| Trojan | Pretends to be a useful program and opens the door to an attacker |
| Ransomware | Encrypts the user's files and asks for money to unlock them |
| Info-stealer / spyware | Steals passwords, browser data and keystrokes (e.g. the *agenttesla* family) |
| Remote access trojan (RAT) | Gives an attacker remote control of the machine (e.g. *xworm*) |
| Worm | Spreads itself to other machines on the network |
| Miner | Uses the machine's processor to mine cryptocurrency (e.g. *xmrig*) |

Malware that shares code and behaviour is grouped into a **family**. We work with Windows programs (the **PE**
format): **Win64** programs and **.NET** programs.

Three ideas make the problem hard:

- **Evasive and zero-day malware.** Some malware is built to slip past detectors, and some is simply new. In
  EMBER2024, the **challenge set** holds malware that *no* antivirus product detected when it was first scanned. It
  is the hardest test we have.
- **Concept drift.** Malware changes every week: new families appear, old ones fade, attackers change their tools.
  Clean software changes too. A detector trained on last year's files slowly gets worse on this year's files, even
  though nothing in the detector changed.
- **False alarms are expensive.** A detector that flags 5% of clean programs is unusable. So we always measure how
  much malware a model catches **while flagging at most 1% (or 0.1%) of clean files**: the *true positive rate at a
  fixed false positive rate*, written **TPR at 1% FPR**.

**Safe by design:** we never touch a real program file. EMBER2024 gives each file as 2,568 numbers already extracted
from it (sizes, imports, section names, byte statistics, strings, signature information, and so on). No binary is
downloaded or run, and we never download the EMBER2024-capa dataset (it contains raw function bytes).

---

## 2. The paper we build on

We implement and extend the benchmark of:

> R. J. Joyce, G. Miller, P. Roth, R. Zak, E. Zaresky-Williams, H. Anderson, E. Raff, J. Holt.
> **"EMBER2024 - A Benchmark Dataset for Holistic Evaluation of Malware Classifiers."** KDD 2025.
> [arXiv:2506.05074](https://arxiv.org/abs/2506.05074) · [code](https://github.com/FutureComputing4AI/EMBER2024) · [data](https://huggingface.co/datasets/joyce8/EMBER2024)

From the paper we take:

- **the dataset and its feature extractor** (`thrember`): 64 weeks of Windows programs, each one turned into 2,568
  numbers;
- **the time-based evaluation**: train on earlier weeks and test on later weeks, never the other way round, so drift
  is part of the test;
- **the challenge set** of evasive malware;
- **the LightGBM baseline** with the published settings. We reproduced it: our LightGBM, trained on our split, gets
  TPR at 1% FPR of 0.9562 on .NET and 0.9808 on Win64, against 0.9566 and 0.9831 for the model the authors published.

We extend it with:

- **a neural detector, ZeroDrift**, built as the tabular residual network of Gorishniy et al.,
  ["Revisiting Deep Learning Models for Tabular Data"](https://arxiv.org/abs/2106.11959) (NeurIPS 2021);
- **a year-long ageing study** and **continual updates with a small label budget**, following the questions raised by
  [SEED](https://arxiv.org/abs/2605.24903) (semi-supervised continual malware detection) and
  [concept drift detection in malware models](https://arxiv.org/abs/2608.13465);
- **a test of what causes the drift**, an **analysis of the network's embedding**, and an **error analysis** of the
  challenge files it misses;
- **a second dataset** (Wi-Fi attacks), a **web demo** and a **public website**.

---

## 3. What we did, in short

| Step | What | Result |
|---|---|---|
| Data | Downloaded EMBER2024 for .NET and Win64, split by week: train 1-48, validate 49-52, test 53-64 | 260,000 / 520,000 training files |
| Baseline | LightGBM with the paper's settings | Matches the published model |
| Model | ZeroDrift, a residual MLP with 2.80 M parameters and a 128-number embedding | Close to LightGBM on Win64, behind on .NET |
| Comparison | Both models on the test weeks and the challenge set | **LightGBM wins every metric** |
| Ageing | Models trained on weeks 1-12, tested for a year | Both age, mainly through **false alarms** (up to 5-6% instead of 1%) |
| Updating | Small labelled slices every 4 weeks after the week-31 shock | +2.9 points of malware caught; most of the false-alarm fix is **re-setting the threshold** |
| Cause | Switching off feature groups to see what caused the week-31 shock | Five import columns explain about 15% of the false-alarm jump |
| Analysis | Embedding families, UMAP map, missed challenge files | Missed files look clean to the model; signed files are hardest |
| Wi-Fi | Same approach on Wi-Fi attack frames | The network catches flood attacks it never saw; LightGBM does not |
| Website | Story page, file explorer, network log viewer | Live on GitHub Pages |

---

## 4. Comparing the models

### The two models

| | LightGBM (baseline) | ZeroDrift (ours) |
|---|---|---|
| Type | Gradient-boosted decision trees | Residual multilayer perceptron (deep learning) |
| Input | 2,568 raw features | Same features, signed log, standardised, clipped at 10 standard deviations |
| Size | Published EMBER2024 settings | 2.80 M parameters |
| Output | Malware score | Malware score **and** a 128-number embedding of the file |
| Tuning | None (published settings) | 6 runs on .NET validation weeks only |

**ZeroDrift's architecture:**

| Stage | Output size |
|---|---|
| Input | 2,568 |
| Linear layer | 512 |
| Residual blocks | 512 → 512 → 256 → 128 |
| BatchNorm, ReLU, linear (embedding) | 128 |
| Linear (classifier) | 1 |

Each residual block is BatchNorm, linear, ReLU, dropout, linear, dropout, plus a shortcut.

**Training:**
- binary cross-entropy, AdamW (weight decay 0.0001), batches of 1,024, cosine learning rate 0.0003, dropout 0.25;
- at most 30 epochs, keeping the epoch with the best average of TPR at 1% and at 0.1% FPR on the validation weeks;
- the decision threshold is the score that gives 1% FPR on the validation weeks;
- all seeds are fixed, and repeating a run gives identical numbers.

![ZeroDrift architecture](report/figures/model_architecture.png)

### Results on the test weeks (53-64)

| Test metric | .NET: ZeroDrift | .NET: LightGBM | Win64: ZeroDrift | Win64: LightGBM |
|---|---|---|---|---|
| TPR at 1% FPR | 0.9094 | **0.9562** | 0.9684 | **0.9808** |
| TPR at 0.1% FPR | 0.6300 | **0.8442** | 0.8921 | **0.9131** |
| ROC-AUC | 0.9956 | **0.9979** | 0.9975 | **0.9987** |
| False alarms at the validation threshold (target 0.01) | 0.0141 | **0.0116** | 0.0096 | **0.0075** |
| Challenge malware detected | 0.7407 | **0.8118** | 0.4410 | **0.5258** |

![Main results](report/figures/main_results.png)

- **LightGBM is better on every metric, for both file types, and in each of the 12 test weeks.** The gap at 1% FPR is
  4.7 points on .NET and 1.2 on Win64.
- **This agrees with the literature:** on tabular data, boosted trees are often as good as or better than deep
  networks (Gorishniy et al.).
- **Where ZeroDrift is still useful:**
  - **The embedding.** It gives a way to find similar files and to explain errors (section 7).
  - **Unseen attacks.** On the Wi-Fi data, the network catches flood attacks it never saw, which the trees miss
    (section 8).
- **No steady decline within the 12 test weeks.** Both models dip in week 59 on .NET and recover.
- **The challenge set stays hard.** ZeroDrift misses a quarter of the .NET challenge files and more than half of the
  Win64 ones.

Per-week results are in `results/weekly/`; the full model section is in [report/model.md](report/model.md).

---

## 5. How the models age over a year

**Setup:**
- Both models were trained on .NET weeks 1-12 and tested on weeks 17-64.
- To separate ageing from having less data, a second pair was trained on weeks 37-48, a window of the same size.

| Training weeks | Test weeks | ZeroDrift TPR at 1% FPR | LightGBM TPR at 1% FPR | ZeroDrift false alarms | LightGBM false alarms |
|---|---|---|---|---|---|
| 1-12 | 17-28 | 0.9372 | **0.9630** | **0.0156** | 0.0165 |
| 1-12 | 29-40 | **0.7420** | 0.7335 | **0.0542** | 0.0630 |
| 1-12 | 41-52 | 0.7633 | **0.8063** | **0.0516** | 0.0594 |
| 1-12 | 53-64 | 0.8459 | **0.8811** | **0.0387** | 0.0451 |
| 37-48 | 53-64 | 0.8912 | **0.9459** | 0.0148 | **0.0137** |

![How the models age](report/figures/drift_year.png)

**Findings:**
- **Both models age.** On the same test weeks, the models trained on recent weeks catch 4.5 (ZeroDrift) and 6.5
  (LightGBM) points more malware.
- **The decline is not steady.** The models hold up for about three months, drop sharply at **week 31**, then partly
  recover.
- **Ageing shows up as false alarms.** The old models still catch at least 95% of malware at their threshold, but flag
  up to 5.4% (ZeroDrift) and 6.3% (LightGBM) of clean files instead of 1%.
- **Neither model ages clearly better than the other.**

---

## 6. Keeping a detector up to date

**Question:** after the week-31 shock, how much does it help to update the model every 4 weeks on a small, labelled
slice of the new files?

**Setup:**
- .NET stream, 3 seeds.
- Every update also re-sets the threshold on a small calibration slice.
- Statistics:
  - a block bootstrap over 4-week blocks, with 95% confidence intervals;
  - a Holm correction over the four main comparisons.

**Results (weeks 33-64, after the shock):**

| Strategy | Labels used | TPR at 1% FPR | False alarms |
|---|---|---|---|
| Frozen model | 0 | 0.786 | 4.98% |
| Re-set the threshold only | 5,999 | 0.786 | 1.50% |
| Random 2.5% slice | 11,998 | 0.815 | 1.32% |
| Uncertainty sampling, 2.5% | 11,998 | 0.820 | 1.48% |
| Random 2.5%, labels one block late | 11,998 | 0.803 | 1.57% |
| Random 10% slice | 29,995 | 0.843 | 1.45% |
| All labels | 239,953 | 0.904 | 1.65% |
| LightGBM, random 2.5% | 11,998 | 0.860 | 1.66% |

![Continual updates](report/figures/continual.png)

**Findings:**
- **Updating helps.** A random 2.5% slice catches **2.9 points more** malware than the frozen model (95% CI 1.9 to 4.0).
- **Most of the false-alarm fix is recalibration.** False alarms fall from 5.0% to 1.3%, but re-setting the threshold
  alone already brings them to 1.5%.
- **No clear effect from smarter strategies.** Uncertainty sampling and a one-block label delay make no clear
  difference after the Holm correction.

**What caused the week-31 shock?**
- The frozen model's false alarms jump from 1.2% to 6.3%.
- We "switched off" each of the 12 feature groups in turn and measured how much of the jump went away.
- Neutralising **five import columns removes about 15%** of it. This is a partial, in-sample lead, not a full
  explanation.
- Details: `results/drift_cause/findings.md`, `results/continual_summary.csv`.

---

## 7. What the network learned, and what it misses

**The data drifts in plain sight.**
- On .NET, xworm grows from 4.0% of training malware to 9.4% of test malware, and agenttesla falls from 6.4% to 3.4%.
- On Win64, mimikatz grows from 0.1% to 14.3%.

**The embedding keeps family information.** ZeroDrift was trained only on "malware or clean", never on families. Even
so, the nearest training file of a test malware file has the same family:

| Compared in | Nearest file has the same family |
|---|---|
| ZeroDrift embedding (128 numbers) | 35.9% |
| Scaled input features (2,568 numbers) | 42.2% |
| Guessing the most common family | 12.8% |

![UMAP map of the embedding](report/figures/embedding_map.png)

**Which challenge files are missed (.NET)?**

| | Files | Share |
|---|---|---|
| Caught by both models | 602 | 72.6% |
| Caught by ZeroDrift only | 12 | 1.4% |
| Caught by LightGBM only | 71 | 8.6% |
| Missed by both | 144 | 17.4% |

- **Two thirds of ZeroDrift's misses are missed by LightGBM too.**
- **Missed files look clean to the model.** Only 40% of their nearest training files are malware, against 99.3% for
  the caught ones.
- **Signed files are the hardest.** A digital signature makes a program look legitimate: ZeroDrift catches 19.4% of
  them and LightGBM 34.7%.
- **More false alarms would catch more.** Allowing 2% or 5% false alarms would catch 79.4% or 87.8% of the challenge
  files.

Full analysis: [report/analysis.md](report/analysis.md).

---

## 8. A second kind of data: Wi-Fi attacks

**Question:** does the approach carry over from program files to network traffic?

**Dataset:** the
[WPA3 Attacks Dataset](https://data.mendeley.com/datasets/cxx5t5nw7z/3) (Halbouni, Ong and Leow; CC BY 4.0).
- A lab capture of one WPA3 access point and 4 stations.
- 12 classes: normal traffic and 11 attacks (deauthentication, disassociation, beacon flood, SAE flood, evil twin,
  rogue AP, SSL stripping, ARP and DNS spoofing, frame aggregation, failed downgrade).

**Method:**
- Each capture is split in time.
- Every identifier is dropped (addresses, frame numbers, times), so a model can't win by recognising the attacker's
  laptop.
- LightGBM is compared with an MLP built from ZeroDrift's residual block.

| Test frames | LightGBM | MLP |
|---|---|---|
| Attack frames caught at 1% false alarms | 0.453 | **0.692** |
| ROC-AUC | **0.975** | 0.973 |
| Macro F1 over 12 classes | **0.829** | 0.685 |

**Findings:**
- **Flood attacks are solved by both models.**
- **Attacks never seen in training:** the MLP still catches **100%** of every flood attack it never saw, while LightGBM
  catches almost none.
- **Shortcut check:** without the radio fields, LightGBM's evil-twin detection falls from 0.99 to 0.00. It was
  recognising where the attacker's radio stood.
- **Drift even within 15 minutes:** a model can tell early from late normal traffic in the same capture (ROC-AUC
  0.806). This is the same lesson as the main project.

Full study: [report/wifi.md](report/wifi.md).

---

## 9. The website and the demos

There are two ways to see the project in a browser.

| | Public website | Live web demo |
|---|---|---|
| Where | https://yassinalamelden.github.io/ZeroDrift/ | `python -m app.web.server`, then http://127.0.0.1:8000 |
| Built with | Next.js static export on GitHub Pages | FastAPI server with the real checkpoints |
| Story page and explorer | Yes (scores saved when the site was built) | Yes (scored live by the model) |
| Paste your own feature record | No | Yes |
| Network and Wi-Fi logs (`/logs`) | No | Yes |

The public site has no server, so it can't parse uploads or run a model. That is why `/logs` and pasting a record
exist only in the live demo.

### The public website, section by section

https://yassinalamelden.github.io/ZeroDrift/ is deployed by GitHub Actions on every change to `website/` on `main`.
Every number on it is read from the committed `results/` files.

**The start page:**
![Hero of the public website](docs/brand/website-home-dark.jpg)

**The problem:** malware changes, a frozen model does not.
![The problem](docs/screenshots/site-problem.jpg)

**The results:** LightGBM wins the table, and the site says so.
![Results table](docs/screenshots/site-results.jpg)

**Drift over the 12 test weeks:** both models dip at week 59.
![Weekly drift](docs/screenshots/site-drift.jpg)

**How models age:** trained on weeks 1-12, they raise up to 5-6% false alarms.
![How models age](docs/screenshots/site-ageing.jpg)

**Continual updates:** a 2.5% label slice per block, and why most of the false-alarm fix is recalibration.
![Continual updates](docs/screenshots/site-continual.jpg)

**The embedding map:** where the model puts files, and where it gets lost. You can drag, zoom and switch the colouring.
![Embedding map](docs/screenshots/site-map.jpg)

**Where it fails:** challenge-set detection, the hardest groups, and the drift-cause result.
![Where it fails](docs/screenshots/site-fails.jpg)

**Team and links:**
![Team](docs/screenshots/site-team.jpg)

| Explorer (dark) | Explorer (light) | On a phone |
|---|---|---|
| ![](docs/brand/website-explorer-dark.jpg) | ![](docs/brand/website-explorer-light.jpg) | ![](docs/brand/website-home-phone-light.jpg) |

### Trying files in the live demo (`/explorer`)

Pick a real test or challenge file, or paste one EMBER2024 feature record, and the model scores it on the spot.

The page shows:
- the malware probability against the 1%-FPR threshold;
- the decision in plain words;
- the truth, family, week and split;
- the 8 most similar training files in the 128-number embedding, and where the file lands on the map;
- ZeroDrift's and LightGBM's verdicts side by side;
- a what-if slider for the false-alarm rate.

**Caught:** a challenge file that no antivirus detected when it was first seen. ZeroDrift gives it more than 0.99,
and all 8 of its nearest training files are malware.
![A caught challenge file](docs/screenshots/exp-caught.jpg)

**Missed:** a *jalapeno* challenge file scored 0.08. Its nearest training files are clean, so the model lets it
through, which is the failure explained in section 7.
![A missed challenge file](docs/screenshots/exp-missed.jpg)

**False alarm:** a clean test file that the model flags (0.91).
![A false alarm](docs/screenshots/exp-falsealarm.jpg)

**Your own record:** a pasted EMBER2024 feature record of a test file (family *jalapeno*), scored live, caught at
more than 0.99. The record is only numbers; no program file is ever uploaded.
![A pasted feature record](docs/screenshots/exp-paste-caught.jpg)

### Network and Wi-Fi logs in the live demo (`/logs`)

Upload Zeek logs (conn, dns, files) or a Wireshark CSV of Wi-Fi frames, up to 50 MB, or load one of the two samples.

What the page does:
- **Summary:** cards, a device list, a timeline per device, a filterable event table, and a detail pane that links
  the records of one connection.
- **Wi-Fi frames:** scored by the Wi-Fi model from section 8.
- **Downloaded files:** a file whose SHA-256 is in the EMBER2024 test or challenge set gets ZeroDrift's verdict. Only
  the hash is compared; no file is downloaded.
- **Privacy:** every MAC and IP address is replaced by a keyed hash as it is read, and uploads are kept in memory
  only.

**Wi-Fi sample:** 20,000 real frames of the deauthentication capture, from the Wi-Fi model's test period. The model
flags all 14,376 attack frames and none of the 5,624 normal ones, and the page finds 65 disconnect bursts.
![Wi-Fi log loaded](docs/screenshots/logs-wifi-top.jpg)
![Wi-Fi attack model, bursts and timeline](docs/screenshots/logs-wifi-view.jpg)

**Zeek sample** (constructed, not real traffic): a port scan, failed DNS lookups, and three downloads.
![Zeek log loaded](docs/screenshots/logs-zeek-view.jpg)

Two of the downloads carry the hashes of real challenge files:
- one that ZeroDrift catches;
- one that it misses (LightGBM catches it);
- the third hash is unknown.

![ZeroDrift verdicts for downloaded files](docs/screenshots/logs-zeek-files.jpg)

| Network logs (dark) | Home (light) | On a phone |
|---|---|---|
| ![](docs/brand/app-logs-dark.jpg) | ![](docs/brand/app-home-light.jpg) | ![](docs/brand/app-home-phone-dark.jpg) |

### Gradio demo: `python -m app.demo`

A simpler page at http://127.0.0.1:7860. It shows the same verdict, nearest files and map for one file.

---

## 10. Limits

- **One seed for the main comparison**, so it has no error bars. The continual-update study uses 3 seeds and
  confidence intervals.
- **Validation numbers are slightly optimistic,** because the validation weeks chose the settings, the epoch and the
  threshold. The test numbers are the ones to trust.
- **LightGBM was not tuned** (published settings), so the gap could be wider.
- **The year-long study covers .NET only.** The drift-cause result is an in-sample lead.
- **Contrastive training on families (SupCon) was dropped** to meet the deadline.
- **The Wi-Fi study** comes from one lab with 4 stations and about 15 minutes per scenario, and some classes have
  very few test frames.

---

## 11. Team

| Member | Main contributions |
|---|---|
| **Yassin Mahmoud Alam Elden** (lead) | Repo and reproducibility setup, EMBER2024 data pipeline, shared evaluation, LightGBM baseline, the ZeroDrift model, training and tuning, .NET and Win64 results, year-long ageing study, the written report, the Wi-Fi study and the `/logs` page |
| **Nour Atef** | Continual-update study (update loop, statistics, figures), the drift-cause analysis of the week-31 shock, the website build spec |
| **Moamen Fouad** | Data report, embedding and error analysis, the Gradio demo, the FastAPI web app, the final website on GitHub Pages, the presentation |

---

## 12. Run it yourself

### Repo layout

```
configs/config.yaml   all settings (change one for a single run with --set)
utils/                fixed seeds, config, metrics to CSV, progress display
scripts/              download_data.py (download + vectorize), site data, sample logs
data/                 loaders, preprocessing, data report, Wi-Fi data (raw data and arrays are git-ignored)
models/               residual MLP encoder and heads
train/                training scripts: LightGBM, ZeroDrift, continual updates, Wi-Fi
eval/                 evaluate.py (shared by every model), plots, embeddings, error analysis, drift cause
app/                  Gradio demo (python -m app.demo) and the live web demo (python -m app.web.server)
website/              final website: static Next.js export, deployed to GitHub Pages
report/               report (PDF, Word), sections and figures
results/              metrics CSVs (tracked) -> report tables and website
docs/                 website spec, design guide and screenshots
tests/                run with: python -m pytest
notebooks/            exploration only
```

### Setup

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

### Data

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

### Train and evaluate

```bash
python -m train.train_lgbm               # our LightGBM
python -m train.train_lgbm --official    # score the published LightGBM model
python -m train.train_zerodrift          # ZeroDrift
```

Add `--set data.file_type=Win64` to run any of these on Win64. Each one scores the test weeks and the challenge set, and adds a row to `results/`. Details are in [train/README.md](train/README.md).

### Analysis, demos and website

```bash
python -m eval.embeddings                # family test + UMAP map of the ZeroDrift embedding
python -m eval.error_analysis            # which challenge files are missed, and why
python -m eval.plots                     # every figure of the report
python -m app.demo                       # Gradio demo at http://127.0.0.1:7860
python -m app.web.server                 # live web demo (story page, explorer, logs) at http://127.0.0.1:8000
python -m scripts.build_site_data        # data of the final website, then see website/README.md
```

These need the checkpoint in `checkpoints/<file_type>/zerodrift.pt`. Details are in [eval/README.md](eval/README.md), [app/README.md](app/README.md) and [website/README.md](website/README.md). The Wi-Fi commands are in [report/wifi.md](report/wifi.md#how-to-rebuild-these-numbers).

### Share the live demo

GitHub Pages serves only the static website; the explorer's pasted records and the log viewer need the Python server. Two ways to put it online:

- **Quick link from your own machine:** start `python -m app.web.server`, then in a second terminal run `cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000` ([cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/), free, no account). It prints a public `https://….trycloudflare.com` link that works while both stay open; the link changes on each run.
- **Container:** `python -m scripts.build_space` assembles a 208 MB folder in `build/hf-space/` with a Dockerfile, which runs the demo without the big feature arrays. It can be uploaded to a Hugging Face Space (Docker Spaces need a paid plan) or run on any container host. Steps are in [deploy/hf-space/HOWTO.md](deploy/hf-space/HOWTO.md).

### Metrics

Primary: TPR at 1% and 0.1% FPR. Secondary: ROC-AUC, false alarms at the validation threshold, per-week F1, AUT, challenge-set detection rate at the 1% FPR threshold.

### Working together

- One branch per task (`feat/wp3-training`, `docs/report-model`, ...), open a PR into `main`, one teammate reviews.
- Every run loads `configs/config.yaml` through `utils.config.load_config()` so seeds are always fixed.
- Every run writes its metrics with `utils.results.log_metrics()` into `results/`.
- Checkpoints and data go to the shared Google Drive / Kaggle datasets, not git.

---

## 13. References

1. R. J. Joyce et al. "EMBER2024 - A Benchmark Dataset for Holistic Evaluation of Malware Classifiers." KDD 2025. https://arxiv.org/abs/2506.05074 · dataset: https://huggingface.co/datasets/joyce8/EMBER2024
2. Y. Gorishniy, I. Rubachev, V. Khrulkov, A. Babenko. "Revisiting Deep Learning Models for Tabular Data." NeurIPS 2021. https://arxiv.org/abs/2106.11959
3. SEED: semi-supervised continual malware detection. https://arxiv.org/abs/2605.24903
4. Concept drift detection in malware models. https://arxiv.org/abs/2608.13465
5. A. Halbouni, L.-Y. Ong, M.-C. Leow. WPA3 Attacks Dataset. Mendeley Data, v3. doi:10.17632/cxx5t5nw7z.3 (CC BY 4.0).
