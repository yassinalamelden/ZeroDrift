# data/ — WP1 Data pipeline (Days 1-3) · Owner: Moamen

Code for loading EMBER2024 vectors lives here. Downloads go in `data/raw/`, arrays in `data/processed/<file_type>/`; both are git-ignored.

`python -m scripts.download_data` writes, for each of `train`, `test` and `challenge`:

- `X_<split>.npy`: raw float32 features, 2,568 per file. Open with `np.load(path, mmap_mode="r")`.
- `meta_<split>.parquet`: `sha256, label, family, week, file_type, first_submission_date`, in the same row order. `family` is empty for benign files and for malware without a known family.

## Loading

```python
from data.dataset import load_split, make_loader

split = load_split(cfg, "val")       # train | val | test | challenge
split.X, split.y, split.meta         # raw features (memory-mapped), labels, metadata
for x, y, rows in make_loader(cfg, "train"):
    ...                              # x is scaled; split.meta[rows] gives family, week, sha256
```

- `train` is weeks 1-48 and `val` is weeks 49-52 of the same file.
- Use `split.X` (raw) for LightGBM and `make_loader` (scaled) for neural models.
- The scaler is fitted on the training weeks only: signed log1p, standardize, clip. It is saved as `scaler.npz` next to the arrays and refitted when its settings change.

To do
- [x] `python -m scripts.download_data` on .NET, Win64 and the challenge set
- [x] Keep first-seen dates; split train (weeks 1-48), val (49-52), test (12 weeks, by month), challenge
- [x] `preprocess.py`: log1p heavy counts, standardize with train stats only, save the scaler
- [x] `dataset.py`: PyTorch Dataset/DataLoader over memory-mapped arrays
- [x] Data report (class balance per week, top families): `python -m data.report`, figure `data_overview.png`, written up in [report/analysis.md](../report/analysis.md)

Handoff: Day 3, loader works on .NET.

## Feature groups and raw records

`data.feature_groups.feature_groups()` returns cached, half-open column slices in thrember order.

| Group | Columns [start, stop) |
|---|---|
| general | 0, 7 |
| histogram | 7, 263 |
| byteentropy | 263, 519 |
| strings | 519, 696 |
| header | 696, 770 |
| section | 770, 994 |
| imports | 994, 2276 |
| exports | 2276, 2405 |
| datadirectories | 2405, 2439 |
| richheader | 2439, 2472 |
| authenticode | 2472, 2480 |
| pefilewarnings | 2480, 2568 |

`data.raw_records.raw_records(cfg, (first_week, last_week), sha256=None)` streams JSONL directly
from the configured train and test zips without unpacking them. Both week bounds are inclusive.
It yields each matching file hash once across the window. Pass a set of hashes to filter the
output. Use `flatten(record)` from the same module for list-valued profile fields.
