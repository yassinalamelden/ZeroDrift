# eval/ — WP2 + WP5 Evaluation (Days 2-4, 9-12) · Owner: Moamen

Every model goes through the same two steps:

```python
from eval.evaluate import save_scores
save_scores(cfg, "my_run", {"val": ..., "test": ..., "challenge": ...})   # same row order as load_split
```

```bash
python -m eval.evaluate my_run --csv baselines    # or zerodrift, ablation
```

| Metric | Meaning |
|---|---|
| `test_tpr_at_1fpr`, `test_tpr_at_01fpr` | Primary: TPR at 1% and 0.1% FPR, from the test ROC curve |
| `test_roc_auc` | ROC-AUC on the test weeks |
| `threshold` | Decision threshold: 1% FPR on the validation weeks, never on test |
| `test_tpr`, `test_fpr`, `test_f1` | Results on test at that threshold |
| `challenge_detection` | Share of challenge files caught at that threshold |
| `challenge_detection_test_threshold` | Same, with the threshold set on test benign files. Only for comparison with other work |
| `aut_f1`, `aut_tpr_at_1fpr` | Area under time over the 12 test weeks |

The official LightGBM models were trained on weeks 1-52, which include our validation weeks. Compare them on the test ROC metrics and `challenge_detection_test_threshold`; their validation-based threshold is not reliable.

- [x] `evaluate.py`
- [x] Score the official LightGBM models on our splits: `python -m train.train_lgbm --official`
- [x] `plots.py`: every figure of the report, from the CSVs: `python -m eval.plots`
- [ ] UMAP/t-SNE embedding map, added to `plots.py`
- [ ] Error analysis of the missed challenge files

Handoff: Day 4, evaluate.py + baseline number to beat.

## Continual study statistics (WP4)

Run `python -m eval.continual_stats` from the repository root after the stream writes its weekly and block CSVs. For each run, share, delay and seed, the command uses the newest invocation with a matching block row. It overwrites three files under `results/`.

| File | How to read it |
|---|---|
| `continual_summary.csv` | Each seed contributes its mean weekly score within the period. The table reports the mean and sample standard deviation across those seeds. A single seed has an empty standard deviation. `labels_total` is the largest cumulative label count in that period. |
| `continual_compare.csv` | `a` and `b` identify run/share/delay. A positive `diff` means A scored higher than B. For FPR, a negative difference means fewer false alarms. |
| `continual_checks.csv` | Checks 2–4 test the expected ordering, change in gain after the shock and shuffled-label control. Checks 5–6 are descriptive and leave `passed` empty. The JSON in `detail` contains the measurements. |

Weeks 17–24 are **before**, weeks 33–64 are **after**, and **all** spans weeks 17–64. Transition weeks 25–32 count only toward the overall summary.

The four primary comparisons all use the after period and a 2.5% training share for the updating runs:

1. Random versus frozen on TPR at 1% FPR.
2. Random versus frozen on realized FPR.
3. Uncertainty versus random on TPR at 1% FPR.
4. One-block-delayed random versus immediate random on TPR at 1% FPR.

Each comparison pairs the two seed-averaged scores for the same week. The 95% interval uses 10,000 draws from a non-overlapping block bootstrap with blocks aligned to the 4-week update blocks, so no resampled block straddles two models. The secondary Wilcoxon p-value treats weeks as independent. For exploratory comparisons, `real` means the interval excludes zero. Primary comparisons also require a Holm-adjusted p-value below 0.05. A partial run adjusts for the available primary comparisons and prints which are missing.

Check 5 gives each seed-week equal weight when counting Wilson intervals that cover 1% and measuring the spread of weekly realized FPR. The reference spread is 0.0045 in FPR units. Check 6 uses weeks 53–64. Its `gap_closed` divides the gain over frozen by the recent model's gain over frozen. A value of 0.5 means half the gap closed. A zero reference gap gives a null fraction.
