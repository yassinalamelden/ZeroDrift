# results/

One CSV per experiment family (e.g. `baselines.csv`, `zerodrift.csv`, `ablation.csv`), written by `eval/evaluate.py`. `weekly/<file_type>/<run>.csv` holds the per-week metrics for the drift chart. The CSVs are small and tracked in git so report tables rebuild from them. Raw scores in `scores/` are git-ignored.
