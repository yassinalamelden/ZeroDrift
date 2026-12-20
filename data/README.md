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
