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
- [x] `embeddings.py`: family test and UMAP embedding map of a checkpoint: `python -m eval.embeddings`
- [x] `error_analysis.py`: which challenge files are missed, and why: `python -m eval.error_analysis`

## Embedding and error analysis (WP5)

```bash
python -m eval.embeddings              # checkpoint zerodrift; --run old_window for another one, --no-map to skip UMAP
python -m eval.error_analysis          # compares with the saved scores of train_lgbm; --compare lgbm lgbm_official
python -m eval.plots                   # draws embedding_map, challenge_threshold and challenge_groups too
```

Both read `checkpoints/<file_type>/<run>.pt`. The logits and embeddings of every split are computed once and cached in `results/embeddings/<file_type>/<run>.npz` (git-ignored, about 170 MB for .NET). The analysis also reads `data/raw/challenge.zip` once for tags the arrays leave out: how many antivirus engines detect each file today, and whether it is signed.

| Output | What it holds |
|---|---|
| `results/embeddings.csv` | Family test: share of test malware whose nearest training malware has the same family, in the embedding and in the scaled inputs |
| `results/embedding_map/<file_type>/<run>.csv` | UMAP positions of a training sample, a test sample and all challenge files |
| `results/error_analysis.csv` | Challenge files caught by each model, by both, by neither; neighbours of caught and missed files |
| `results/error_analysis/<file_type>/groups.csv` | Detection rate by antivirus detections today, family label, signature and period |
| `results/error_analysis/<file_type>/families.csv` | Detection rate per family |
| `results/error_analysis/<file_type>/threshold_curve.csv` | Challenge and test detection if more false alarms are allowed |
| `results/error_analysis/<file_type>/missed.csv` | Every challenge file ZeroDrift misses, with its tags and nearest training file |

The findings are written up in [report/analysis.md](../report/analysis.md).

Handoff: Day 4, evaluate.py + baseline number to beat.

## Continual study statistics (WP4)

Run `python -m eval.continual_stats` from the repository root after the stream writes its weekly and block CSVs. For each run, share, delay and seed, the command uses the newest invocation with a matching block row. It overwrites three files under `results/`.

| File | How to read it |
|---|---|
| `continual_summary.csv` | Each seed contributes its mean weekly score within the period. The table reports the mean and sample standard deviation across those seeds. A single seed has an empty standard deviation. `labels_total` is the largest cumulative label count in that period. |
| `continual_compare.csv` | `a` and `b` identify run/share/delay. A positive `diff` means A scored higher than B. For FPR, a negative difference means fewer false alarms. `p_wilcoxon` tests single weeks, `p_block` tests the 4-week block means, `p_holm` adjusts `p_block` for the four primary rows, and `real` is the verdict. |
| `continual_checks.csv` | Checks 2–4 test the expected ordering, change in gain after the shock and shuffled-label control. Checks 5–6 are descriptive and leave `passed` empty. The JSON in `detail` contains the measurements. |

Weeks 17–24 are **before**, weeks 33–64 are **after**, and **all** spans weeks 17–64. Transition weeks 25–32 count only toward the overall summary.

The four primary comparisons all use the after period and a 2.5% training share for the updating runs:

1. Random versus frozen on TPR at 1% FPR.
2. Random versus frozen on realized FPR.
3. Uncertainty versus random on TPR at 1% FPR.
4. One-block-delayed random versus immediate random on TPR at 1% FPR.

Primary 2 compares random updates with the frozen model, so it measures **updates plus recalibration**. Most of its FPR drop comes from recalibration alone: the exploratory rows against `threshold_only` (the frozen model with only its threshold re-set each block) show that random updates lower the FPR by about 0.2 percentage points beyond recalibration, against 3.7 points versus frozen. Every updating arm (random and uncertainty at each share, `all_labels`, the delayed runs, `shuffled_labels`, `lgbm_random`) is also compared with `threshold_only` on TPR at 1% FPR and on FPR. Those rows are exploratory.

Each comparison pairs the two seed-averaged scores for the same week. The 95% interval uses 10,000 draws from a non-overlapping block bootstrap with blocks aligned to the 4-week update blocks, so no resampled block straddles two models. Weeks inside one block share a model, so they are not independent. `p_block` therefore runs a two-sided Wilcoxon test on the block means (8 blocks in the after period; 1.0 if all block differences are zero), and Holm adjusts `p_block`. `p_wilcoxon` on single weeks is kept as a secondary column. Differences of at most 1e-12 count as zero, so float noise cannot make an effect. For exploratory comparisons, `real` means the interval excludes zero. Primary comparisons also require `p_holm` below 0.05. Before-period rows are descriptive only and `real` is always false there, because every arm scores weeks 17–20 with the same start model. A partial run adjusts for the available primary comparisons and prints which are missing.

Check 5 gives each seed-week equal weight when counting Wilson intervals that cover 1%. Its `fpr_std` is the standard deviation of weekly realized FPR over weeks 33–64, computed within each seed and averaged over seeds. The result rows do not store the weekly clean-file count, so the binomial spread is not reported; the reference spread is 0.0045 in FPR units. Check 6 uses weeks 53–64. Its `gap_closed` divides the gain over frozen by the recent model's gain over frozen. A value of 0.5 means half the gap closed. A zero reference gap gives a null fraction.

## Frozen detector drift (WP4)

Run `python -m eval.drift_cause` on the prepared .NET data and local raw JSONL archives. The frozen detector uses its weeks 13–16 validation logit for both the baseline (17–24) and shock (31–40) FPR. Each file has equal weight within its window.

Under `results/drift_cause/`, `fp_profile.csv` compares raw metadata from false alarms with 5,000 sampled clean training files. Each value counts once per file. Lift divides the false-positive share by the reference share, with a floor of one reference file. `group_shift.csv` contains clean and malware PSI on scaled inputs, held-out domain AUC and grouped gain on clean raw inputs, and the difference in mean signed old-tree SHAP contributions between false alarms and the reference sample.

`intervention_groups.csv` replaces one group at a time with its measured post-clipping training mean. The fraction removed divides the FPR reduction by the original excess over baseline. In the group with the largest fraction, `intervention_columns.csv` compares the highest clean-PSI columns against 20 seeded random sets for each effective size. Constant reference columns are excluded. Each TPR uses the rescored after-window threshold at 1% FPR.

`findings.md` reports a cause as proven for this model intervention when the targeted fraction strictly exceeds its same-size controls' 95th percentile and recall falls by at most five percentage points. Recall gains also qualify. The smallest qualifying size wins. The Stage A and Stage B tables show TPR at 1% FPR (a ranking metric with a fresh threshold) next to `tpr_at_threshold`, the malware recall at the fixed validation threshold, so the recall guard is not only a ranking measure.

Lift rankings require a value to appear in at least 20 false positives and at least 1% of all false positives. The findings identify fields with no qualifying values and say how often that field is non-empty in false positives and in clean reference files, so an empty field is not mistaken for an uninformative one. A descriptive ranking agrees with the intervention if the Stage A winner places in its top three. Stage B reports strict wins over the controls and the empirical upper-tail probability, counting ties against the targeted set. Selecting the winner and evaluating it on the same weeks makes its estimated effect optimistic. A passing intervention that removes less than half the jump is reported as an in-sample partial cause: the group and size were chosen on the same weeks used to measure them, so it is a lead, not a proof. A cause removing at least half the jump is still reported with that in-sample caveat.
