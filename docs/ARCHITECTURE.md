# 🏗️ Architecture

How ZeroDrift is built, module by module, and the reason behind each main decision.

![Project workflow](../report/figures/workflow.png)

## 1. Data: numbers only, split by time

| Module | Job |
|---|---|
| `scripts/download_data.py` | Downloads a fixed version of EMBER2024 and turns each record into 2,568 numbers |
| `data/dataset.py` | Loads a split by week, from memory-mapped arrays |
| `data/preprocess.py` | Signed log, standardize, clip to 10 standard deviations |
| `data/report.py` | Files per week, class balance, families |

EMBER2024 publishes features that were already extracted from each program. We never download a program.

![Time split](../report/figures/time_split.png)

**Why split by week and not at random?** A random split lets a model train on files from the same weeks it is tested on, which hides ageing. We train on weeks 1-48, choose settings and thresholds on 49-52, and test on 53-64. The scaler is fitted on the training weeks only.

**Why a signed logarithm?** Many features are sizes and counts that reach into the billions. A network cannot learn from that range directly. LightGBM only needs the order of values, so it gets the raw numbers.

## 2. Models

| Module | Job |
|---|---|
| `models/resmlp.py` | The ZeroDrift network |
| `train/train_zerodrift.py` | AdamW, cosine schedule, early stopping |
| `train/train_lgbm.py` | The baseline, with the published EMBER2024 settings |
| `models/checkpoint.py` | One file with weights, settings, scaler and threshold |

![Model architecture](../report/figures/model_architecture.png)

ZeroDrift is a residual MLP with four blocks (512, 512, 256, 128) and 2.80 million parameters. It follows the tabular ResNet of [Gorishniy et al.](https://arxiv.org/abs/2106.11959), with blocks that get narrower. It returns a logit, and a 128-number embedding that places similar files close together.

**Why early stopping on two metrics?** Stopping on TPR at 1% FPR alone chose an epoch that was strong at 1% FPR (0.9458) and weak at 0.1% (0.4712). We stop on the average of the two.

**Why put the scaler and threshold in the checkpoint?** A score is only meaningful with the exact scaling and threshold it was trained with. One file means they cannot be mixed up.

## 3. One evaluation for every model

`eval/evaluate.py` scores every model the same way: a model only provides its scores, and the evaluator does the rest.

- **TPR at 1% and 0.1% FPR** come from the test ROC curve. They compare models.
- **The decision threshold** gives 1% FPR on clean validation files. It never sees test data.
- **Challenge detection** uses that same threshold.

Results are appended to CSVs in `results/`, which are tracked in git. Tables, figures and websites read those files.

## 4. Drift

| Module | Question |
|---|---|
| `train/drift_horizon.py` | How do both models age over a year? |
| `train/continual.py` | What do a few new labels repair? |
| `eval/continual_stats.py` | Is the difference larger than noise? |
| `eval/drift_cause.py` | Which features drive the new false alarms? |

**Test, then update.** The stream runs in 4-week blocks. Each block is scored first and only then used for an update, so a model is never tested on a file it has learned from.

**Two separate slices.** In each block, a random 2.5% sets the threshold and is never trained on. The training share is drawn separately. The recommended setting therefore labels 5% of a block: 2.5% to train and 2.5% for the threshold.

**Controls.** `frozen` never changes. `threshold_only` separates recalibration from learning. `shuffled_labels` checks that the gain needs correct labels. Without `threshold_only` we would have credited the updates with a false-alarm drop that comes mostly from recalibration.

**Weeks are not independent.** The four weeks of a block share one model, so the statistics work on blocks: a block bootstrap for the intervals, a Wilcoxon test on block means, and a Holm correction over the four primary comparisons.

## 5. Interfaces

| Part | Built with | Runs the model? |
|---|---|---|
| `app/demo.py` | Gradio | Yes |
| `app/web/` | FastAPI, plain HTML, CSS and JavaScript | Yes |
| `website/` | Next.js static export on GitHub Pages | No: verdicts are saved when the site is built |

```
results/*.csv ──► app/web/site_data.py ──┬──► live demo (/api/site)
                                         └──► scripts/build_site_data.py ──► website/public/data/*.json
```

**The numbers cannot drift from the results.** Both sites read their results from the CSVs through `app/web/site_data.py`. `tests/test_site_json.py` fails if the committed JSON no longer matches the CSVs, and `npm run check` fails if a number on the built story page is not in the JSON.

**Network logs.** `/logs` reads Zeek logs and Wireshark CSVs. Each MAC and IP address is replaced by a keyed hash as it is read. Uploads stay in memory and expire after 30 idle minutes. A downloaded file is matched by its SHA-256 only. The live router feed is off unless the server starts with `--syslog`.

## 6. Wi-Fi

`data/wifi.py` and `train/train_wifi.py` repeat the approach on 802.11 frames: LightGBM against a smaller residual MLP (blocks of 256, 256 and 128). Fields that identify a device or session are dropped, so a model cannot win by recognising the attacker's laptop. Details: [report/wifi.md](../report/wifi.md).

## Settings, seeds and tests

- Experiment settings live in `configs/config.yaml`. Change one for a single run with `--set`, for example `--set data.file_type=Win64`.
- `load_config()` sets the random seeds. Repeating the .NET run gave identical metrics for every epoch.
- `python -m pytest` runs 199 tests. Tests that need the data or a checkpoint are skipped when those are missing.
