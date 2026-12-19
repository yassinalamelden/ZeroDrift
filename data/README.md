# data/ — WP1 Data pipeline (Days 1-3) · Owner: Moamen

Code for loading EMBER2024 vectors lives here. Downloads go in `data/raw/`, arrays in `data/processed/<file_type>/`; both are git-ignored.

`python -m scripts.download_data` writes, for each of `train`, `test` and `challenge`:

- `X_<split>.npy`: raw float32 features, 2,568 per file. Open with `np.load(path, mmap_mode="r")`.
- `meta_<split>.parquet`: `sha256, label, family, week, file_type, first_submission_date`, in the same row order. `family` is empty for benign files and for malware without a known family.

Validation is weeks 49-52 of `train`; split it by the `week` column.

To do
- [ ] `python -m scripts.download_data` on .NET first, then Win64 + challenge
- [ ] Keep first-seen dates; split train (weeks 1-48), val (49-52), test (12 weeks, by month), challenge
- [ ] `preprocess.py`: log1p heavy counts, standardize with train stats only, save the scaler
- [ ] `dataset.py`: PyTorch Dataset/DataLoader over memory-mapped arrays
- [ ] One-page data report (class balance per week, top families)

Handoff: Day 3, loader works on .NET.
