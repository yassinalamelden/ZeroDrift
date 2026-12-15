# data/ — WP1 Data pipeline (Days 1-3) · Owner: Moamen

Code for loading EMBER2024 vectors lives here. The arrays themselves go in `data/raw/` and are git-ignored.

To do
- [ ] `python -m scripts.download_data` on .NET first, then Win64 + challenge
- [ ] Keep first-seen dates; split train (weeks 1-48), val (49-52), test (12 weeks, by month), challenge
- [ ] `preprocess.py`: log1p heavy counts, standardize with train stats only, save the scaler
- [ ] `dataset.py`: PyTorch Dataset/DataLoader over memory-mapped arrays
- [ ] One-page data report (class balance per week, top families)

Handoff: Day 3, loader works on .NET.
