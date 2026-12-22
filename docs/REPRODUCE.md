# 🔁 Reproduce Every Result

Run every command from the repository root, after the [setup](../README.md#%EF%B8%8F-installation-and-setup).

## What you need

- About 1.2 GB of downloads and 3.3 GB of arrays for .NET, or 7.0 GB and 6.6 GB for Win64. Building the arrays briefly needs extra space, up to the size of the largest array.
- Python 3.10 or newer. We used a laptop with an RTX 4050 (6 GB) and 16 GB of RAM.
- Everything runs without a GPU, but training the networks is slower.

## Order

| # | Command | Needs | Writes |
|---|---|---|---|
| 1 | `python -m scripts.download_data` | internet | `data/processed/<file_type>/` |
| 2 | `python -m data.report` | 1 | `results/data_report/` |
| 3 | `python -m train.train_lgbm` | 1 | `results/baselines.csv`, `results/weekly/` |
| 4 | `python -m train.train_lgbm --official` | 1 | `results/baselines.csv` (published model) |
| 5 | `python -m train.train_zerodrift` | 1 | `results/zerodrift.csv`, `results/weekly/`, `results/history/`, checkpoint |
| 6 | `python -m train.drift_horizon` | 1 | `results/drift_horizon.csv`, `results/weekly/`, old-window checkpoint |
| 7 | `python -m train.continual` | 6 | `results/continual.csv`, `results/continual_weekly.csv` |
| 8 | `python -m eval.continual_stats` | 7 | `results/continual_summary.csv`, `continual_compare.csv`, `continual_checks.csv` |
| 9 | `python -m eval.drift_cause` | 6 | `results/drift_cause/` |
| 10 | `python -m eval.embeddings` | 5 | `results/embeddings.csv`, `results/embedding_map/` |
| 11 | `python -m eval.error_analysis` | 3, 5 | `results/error_analysis.csv`, `results/error_analysis/` |
| 12 | `python -m eval.plots` | the CSVs | `report/figures/` |
| 13 | `python -m scripts.build_site_data` | 3, 5, 10, 11 | `website/public/data/` |

For Win64, add `--set data.file_type=Win64` to steps 1, 2, 3, 4 and 5.

The challenge archive (32 MB) holds 6,315 files of all types, and we keep only those of the chosen file type. EMBER2024 contains repeats: we keep each file once, at its first appearance.

On our laptop, one ZeroDrift run took about 1.5 minutes on .NET and 2 minutes on Win64. Step 6 took 17 minutes, most of it for LightGBM.

## Which file is behind which result

| Result | File |
|---|---|
| Main results table | `results/zerodrift.csv` (run `zerodrift`), `results/baselines.csv` (run `lgbm`) |
| Weekly results | `results/weekly/<file_type>/zerodrift.csv` and `lgbm.csv` |
| Tuning table | `results/tuning.csv`, `results/history/` |
| Drift over a year | `results/drift_horizon.csv` |
| Continual updates | `results/continual_summary.csv` |
| Gains, intervals and p-values | `results/continual_compare.csv` |
| Drift cause | `results/drift_cause/` |
| Family test | `results/embeddings.csv` |
| Challenge set overlap and groups | `results/error_analysis.csv`, `results/error_analysis/Dot_Net/groups.csv` |

Result files grow: a rerun appends a row. Read the last row of a run for the current value.

## Wi-Fi

Download the [WPA3 Attacks Dataset](https://doi.org/10.17632/cxx5t5nw7z.3) into `data/raw/wpa3/`, then:

```bash
python -m data.wifi                              # check captures, labels and split sizes
python -m train.train_wifi --tune                # results/wifi_tuning.csv, validation only
python -m train.train_wifi                       # results/wifi.csv, results/wifi_classes.csv
python -m train.train_wifi --unseen --skip-main  # results/wifi_unseen.csv
python -m train.train_wifi --no-radio            # rows named *_noradio
python -m train.train_wifi --drift-check         # results/wifi_drift.csv
```

## Check your copy

```bash
python -m pytest                                 # 199 tests; those without data or a checkpoint are skipped
cd website && npm install && npm run build && npm run check
```

Seeds are fixed, and repeating the .NET run on the same machine gave identical metrics. Another GPU, driver or library version can change the last decimals.
