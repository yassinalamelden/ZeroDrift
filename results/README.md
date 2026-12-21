# results/

One CSV per experiment family (e.g. `baselines.csv`, `zerodrift.csv`, `ablation.csv`), written by `eval/evaluate.py`. `weekly/<file_type>/<run>.csv` holds the per-week metrics for the drift chart. `history/<file_type>/<run>.csv` holds the training curves, and `tuning.csv` compares settings on validation only. Its first seven rows (2026-12-20) show the epoch with the best TPR at 1% FPR; the rule then changed to the average of TPR at 1% and 0.1% FPR. The curves in `history/` hold every epoch, so both rules can be compared. `drift_horizon.csv` compares models trained on weeks 1-12 and 37-48, per block of 12 test weeks. `data_report/<file_type>/` holds files per week and per family (`python -m data.report`). `embeddings.csv` and `embedding_map/` hold the family test and the UMAP map (`python -m eval.embeddings`), and `error_analysis.csv` and `error_analysis/` the analysis of the challenge files (`python -m eval.error_analysis`); see [eval/README.md](../eval/README.md). The CSVs are small and tracked in git so report tables rebuild from them. Raw scores in `scores/` and the embedding cache in `embeddings/` are git-ignored.

WP4 appends one row per scored block to `continual.csv` and one row per calendar week to `continual_weekly.csv`. Each row identifies the run, training share, delay, seed and file type. Reruns append with a new `started` timestamp shared by both files. Each run configuration writes its weekly rows in one batch, then its block rows in one batch. The configuration is complete only when its block rows exist for that `started` timestamp. The planned `continual_stats` summary uses the newest complete `started` for each configuration and ignores weekly rows from interrupted reruns.

Rebuilt by `python -m eval.continual_stats` (only the study's file type, newest complete run of each configuration):

- `continual_summary.csv`: per run, share, delay and period, the mean and across-seed standard deviation of each metric, `labels_total` and `seeds`.
- `continual_compare.csv`: paired comparisons with `diff`, `ci_low`, `ci_high`, `p_wilcoxon` (weekly), `p_block` (4-week block means), `p_holm` (primary rows only, from `p_block`) and `real`. Primary 2 (random versus frozen on FPR) measures updates plus recalibration; the rows against `threshold_only` separate the two.
- `continual_checks.csv`: checks 2-6 with a JSON `detail`.

`labels_used` counts the labels drawn so far, including labels that have not yet arrived in the delay runs.

`drift_cause/` (from `python -m eval.drift_cause`) holds `fp_profile.csv`, `group_shift.csv`, `intervention_groups.csv` (Stage A), `intervention_columns.csv` (Stage B, with `tpr_at_threshold`) and `findings.md`, the numbers behind every claim.
