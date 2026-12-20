# WP4: why the old model ages, and how many labels fix it (design)

Owner: Nour Atef. Status: approved by Nour on 2026-12-20.
Decided with Nour: the "deeper" version with the recommended cut (cause analysis with an intervention test, a
label-budget curve, label delay, a calibration check, placebo and shuffled-label controls, proper statistics);
a calibration slice that is never trained on. Out of scope for now: drift-triggered updates, diversity sampling,
the Chen et al. (USENIX Security 2023) baseline, Win64.

## Intent

The report (§7) shows that ZeroDrift trained on .NET weeks 1-12 ages suddenly in week 31: it still catches at
least 95% of malware, but its false alarms at the validation threshold jump from about 1.5% to 5-6%. The report
says "we do not know what caused it". WP4 answers two questions a security-ML reviewer would ask:

1. **What caused the jump?** Shown with evidence, and proven with an intervention, not guessed.
2. **How many labels per block does it take to hold false alarms near 1%, and what part of the fix is the
   threshold versus the network?** Measured as a curve, with realistic label delay and honest statistics.

The answers become the report's robustness section, its "with and without continual updates" drift chart and
the WP4 ablation table. Every number must be defensible line by line: Nour presents it.

## Goals

**Part 1: drift cause analysis** (`eval/drift_cause.py`)

- Characterize the clean files the frozen model wrongly flags in weeks 31-40 against the clean files of weeks
  1-12, using the raw JSONL fields.
- Rank the 12 feature groups by how much they shifted and by how much they push those files toward "malicious".
- Prove the top explanation with an intervention on the frozen ZeroDrift model.

**Part 2: continual updates study** (`train/continual.py`, `eval/continual_stats.py`)

- A test-then-update loop over weeks 17-64 in 4-week blocks, starting from the old model.
- A label-budget curve, a label-delay run, the controls, and the statistics below.

## Non-goals

- SupCon, pseudo-labels, FT-Transformer (dropped in report §9.3). The unused `continual.pseudo_label_threshold`
  setting is removed.
- Win64, the challenge set (it spans all 64 weeks, so it measures evasion, not ageing).
- Refitting the feature scaler: the old model's inputs are scaled with weeks 1-12 and must stay that way.
- Drift-triggered updates, diversity sampling, other published baselines (next steps in the report).

## Anti-goals (failures even if the code runs)

- **Leakage:** a label from block k used before block k is scored.
- **A biased threshold:** set from hand-picked files or from files the model trained on.
- **Tuning on the stream:** fine-tuning settings come from `config.yaml` as they are; nothing is tuned on
  weeks 17-64.
- **A story without proof:** a cause named in the report that the intervention does not confirm.
- **Claims inside the noise:** a difference reported as real when its confidence interval includes zero.

## Constraints

- Reuse the pipeline, do not copy it: `load_split`, `Scaler`, `models.checkpoint.load_checkpoint`,
  `train_zerodrift.predict`, `eval.evaluate` (`threshold_at_fpr`, `tpr_at_fpr`, `rates`),
  `train_lgbm.prepare/fit/predict`, `drift_horizon.window_config/test_parts/lgbm_scores`,
  `utils.results.log_metrics`, `utils.seed`.
- Weeks 17-52 are in `X_train.npy`, weeks 53-64 in `X_test.npy`; blocks never cross week 52/53.
- Raw records are read straight from `data/raw/Dot_Net_{train,test}.zip` (one JSONL per week), as
  `scripts/download_data.py` does. Never unpack them to disk. Never use the separate EMBER2024-capa dataset.
- Deterministic for a given seed. Runs on an RTX 3060 (12 GB) with 16 GB RAM.
- Repo style: short functions with docstrings, plain names, config-driven, `--set` overrides, CSV outputs that
  rebuild report tables, figures in `eval/plots.py`.

## Approaches considered

- **A. Updated vs frozen only.** Rejected: cannot say why updates help.
- **B. A plus controls** (threshold only, random vs uncertainty, all labels, LightGBM). Superseded by C.
- **C. B plus cause analysis, budget curve, label delay, calibration check, controls and statistics (chosen).**
  About 2.5 days of build and run, all local.
- **D. C plus drift-triggered updates, diversity sampling and published baselines.** Rejected for now: another
  2 days before the slides and report section.

## Part 1: drift cause analysis

### Inputs

- Frozen model: `checkpoints/Dot_Net/old_window.pt` (Nour's upload; copy the file as is, it is already a torch
  archive). Its training history matches `results/history/Dot_Net/horizon_old_zerodrift.csv` exactly.
- Old LightGBM: trained as in `drift_horizon.lgbm_scores` on weeks 1-12 (for SHAP; it ages the same way).
- Processed arrays and raw JSONL for weeks 1-12 (before) and 31-40 (after the shock).

### Feature groups

The 2,568 columns are thrember's 12 groups, in this order and size: general 7, histogram 256, byteentropy 256,
strings 177, header 74, section 224, imports 1282, exports 129, datadirectories 34, richheader 33,
authenticode 8, pefilewarnings 88. The code builds the column ranges from thrember's extractor
(`PEFeatureExtractor().features`, each with `.name` and `.dim`) and asserts they sum to the array width.

### Steps

1. **Who are the false alarms?** At the frozen model's validation threshold, take the clean files of weeks 31-40
   it flags (FP) and compare them with the clean files of weeks 1-12 on raw fields: top imported DLLs and
   functions, section names, signed or not (`authenticode.num_certs`), header machine/subsystem/linker version,
   size, `detection_ratio` (are they clean files some antivirus engines flag?), `file_property`, and the capa
   `caps` namespaces. Output: for each field, the values most over-represented among the FPs, with counts and
   shares in both periods.
2. **Which groups shifted?** Per group, the population stability index (PSI) of each scaled column between
   weeks 1-12 and weeks 31-40 (10 quantile bins from weeks 1-12), averaged over the group's non-constant
   columns; computed separately for clean files and for malware.
3. **Which groups tell old from new?** A LightGBM domain classifier: clean files of weeks 1-12 (label 0) vs
   weeks 31-40 (label 1), 5-fold, reporting its AUC and its gain importance summed per group.
4. **Which groups push the false alarms?** The old LightGBM's SHAP values (`predict(..., pred_contrib=True)`)
   for the week 31-40 FPs and for weeks 1-12 clean files, mean per group; the difference shows which groups
   moved the clean files toward "malicious".
5. **Intervention (the proof).** "Neutralize" a set of columns = set their scaled value to 0 (the weeks 1-12
   mean) for every file of weeks 31-40, rescore with the frozen ZeroDrift, and measure FPR at the validation
   threshold and TPR at 1% FPR.
   - Fraction of the jump removed = (FPR_shock - FPR_neutralized) / (FPR_shock - FPR_before), with FPR_shock on
     weeks 31-40 unchanged and FPR_before on weeks 17-24 (the weeks where the frozen model is still at about 1%).
   - **Stage A, every group:** neutralize each of the 12 groups in turn (12 rows, descriptive). Steps 2-4 are
     descriptive too; the intervention is the causal test, and the report says whether 2-4 agree with it.
   - **Stage B, inside the top group** (largest fraction removed in stage A): neutralize its k most shifted
     columns (by clean-file PSI from step 2) for k in 5, 20, 50, against 20 random sets of k non-constant columns
     drawn from the same group, per k. This works for any group size, including imports (1,282 columns), and
     points to specific features.
   - The report may name a cause only if, for some k, the top-k fraction removed is above the 95th percentile of
     its 20 random controls and TPR at 1% FPR drops by at most 5 points. Otherwise it says no cause was proven.

### Outputs

`results/drift_cause/` with `fp_profile.csv` (step 1), `group_shift.csv` (steps 2-4, one row per group),
`intervention_groups.csv` (step 5, stage A) and `intervention_columns.csv` (stage B and its controls); `report/figures/drift_cause.png` (group shift and intervention
bars); a short `results/drift_cause/findings.md` with the numbers that back each claim.

CLI: `python -m eval.drift_cause` (weeks from config: `drift_cause.before: [1, 12]`, `after: [31, 40]`).

## Part 2: continual updates study

### The loop

```
threshold = 1% FPR on the validation weeks 13-16 (as in the drift experiment)
for block in 17-20, 21-24, ..., 61-64:
    1. score every file of the block with the current model     -> metrics for this block
    2. draw this block's calibration slice and training slice
    3. update with the slices that have arrived (see label delay)
    4. re-set the threshold from the calibration slices that have arrived
```

Step 1 sees nothing of its block's labels, so each block is scored by a model that never saw them.

### Slices

- **Calibration slice:** `calibration_share = 0.025` of the block (about 500 files, 250 clean), a uniform random
  sample drawn with the seed. **The same rows in every run for a given seed and block.** Used only for the
  threshold; never enters training.
- **Training slice:** `train_share` of the block, drawn from the files outside the calibration slice by the run's
  rule: `random` (uniform, seeded) or `uncertainty` (logit from step 1 closest to the current threshold). For a
  given seed and share, `random` and `lgbm_random` get the same rows.

### Runs

| Run | Training slice | Shares | Delay | Seeds |
|---|---|---|---|---|
| `frozen` | none, threshold fixed | - | - | 1 |
| `threshold_only` | none, threshold re-set | - | 0 | 3 |
| `random` | random | 0.01, 0.025, 0.05, 0.10 | 0 | 3 |
| `uncertainty` | closest to threshold | 0.01, 0.025, 0.05, 0.10 | 0 | 3 |
| `all_labels` | every file outside calibration | 0.975 | 0 | 3 |
| `random_delay1`, `uncertainty_delay1` | as above | 0.025 | 1 block | 3 |
| `shuffled_labels` | random, labels permuted within the pool | 0.025 | 0 | 3 |
| `lgbm_random` | random, retrain LightGBM | 0.025 | 0 | 1 |

Total labels per block = calibration 2.5% + training share. The budget curve's x-axis is the total.

### Label delay

With `delay_blocks = d`, the update after block k uses training and calibration slices of blocks ≤ k - d only
(labels take one block, 4 weeks, to arrive). With d = 1 the first update happens after block 2.

### Threshold

After each update: `threshold_at_fpr` at 1% on the clean files of the calibration slices of the latest
`threshold_blocks = 2` arrived blocks, scored by the **updated** model. Below `min_benign = 100` clean files,
the threshold stays.

**Noise floor, known before running:** with about 500 clean calibration files, a threshold aimed at 1% FPR lands
at a realized FPR with a standard deviation of about sqrt(0.01 * 0.99 / 500) = 0.45 points. The calibration check
below measures this, and the report states it: holding 1% needs enough calibration labels, not only a better
model.

### Updating ZeroDrift

Training data: the training slices of all arrived blocks, plus as many files drawn at random from weeks 1-12
(replay, capped at all of weeks 1-12). `finetune_epochs = 3`, `finetune_lr = 1e-4`, AdamW with the main weight
decay, `finetune_batch_size = 256`, balanced class weights as in `train_zerodrift.fit`, AMP on GPU. Continues from
the current weights each round; no early stopping (no clean validation set inside the stream; settings fixed in
advance). `shuffled_labels` permutes the labels of the stream part of its training data (not the replay) each
round, with the seed.

### Updating LightGBM

Retrain from scratch each round with the config's settings on weeks 1-12 plus the arrived training slices. The
builder times one retrain first; if it is far above ~5 minutes, continue from the previous model with
`init_model` and 50 extra rounds, and document it.

### Starting point

`checkpoints/Dot_Net/old_window.pt`; if missing, train it with `drift_horizon`'s old window settings and save it.

### Metrics per block

`tpr_at_1fpr`, `tpr_at_01fpr`, `roc_auc` (the block's own ROC, threshold-free); at the run's threshold: `tpr`,
`fpr` with its 95% Wilson interval, `f1`; `threshold`; `labels_used` (cumulative, calibration plus training).

### Statistics (`eval/continual_stats.py`)

Models change every 4 weeks, but metrics are computed **per week** (5,000 files, 2,500 clean), which gives 48
points instead of 12.

- **Periods:** *before* = weeks 17-24 (frozen still at about 1% FPR); *after* = weeks 33-64 (the first block
  scored by a model whose update could have seen shock labels; the shock is in week 31, inside block 29-32).
  Weeks 25-32 are the transition and belong to neither period (they still count in the all-weeks averages).
- Per run: mean over seeds of the weekly average (area under time) of each metric, per period and overall, with
  the std over seeds.
- **Paired comparisons:** the weekly difference between two runs (each averaged over its seeds), with a 95%
  interval from a non-overlapping block bootstrap with blocks aligned to the 4-week update blocks, so no resampled block straddles two models, 10,000 resamples, seed 0. A Wilcoxon signed-rank p-value over the weeks is
  reported as secondary, with that caveat.
- **Four primary comparisons, fixed now, Holm-corrected together:**
  1. `random` 2.5% vs `frozen`, after, TPR at 1% FPR
  2. `random` 2.5% vs `frozen`, after, FPR at the run's threshold
  3. `uncertainty` 2.5% vs `random` 2.5%, after, TPR at 1% FPR
  4. `random_delay1` vs `random` 2.5%, after, TPR at 1% FPR
  Every other comparison is marked exploratory in `continual_compare.csv` (column `primary`), and the report
  presents it as such.
- **Holm uses a block-level p-value (`p_block`):** a Wilcoxon signed-rank test on the 8 after-period update-block
  means (weeks 33-36, ..., 61-64) of the weekly difference. Weeks inside one block are scored by the same model, so
  a test over weeks would overstate the sample size. With 8 blocks the smallest two-sided p is 2/256 = 0.0078. The
  weekly Wilcoxon stays in the table as a secondary column (`p_wilcoxon`).
- A difference is called real only if its interval excludes zero (and, for the primary four, its Holm-adjusted
  `p_block` is below 0.05). Differences of at most 1e-12 count as zero (floating-point noise from averaging
  identical seeds). Comparisons in the before period (weeks 17-24) are descriptive only and never real: that period
  has two update blocks, and the first is scored by the same start model in every ZeroDrift arm.

## Checks that prove the results are right

1. **Frozen reproduces the drift experiment.** `frozen`'s weekly `tpr_at_1fpr` and `fpr` match
   `results/weekly/Dot_Net/horizon_old_zerodrift.csv` for weeks 17-64. The checkpoint was saved on an RTX 4050 and
   runs here on an RTX 3060: a gap of one or two files in a week is a match (report it); a larger gap stops
   everything.
2. **Expected order:** `all_labels` ≥ `random` 10% ≥ `random` 2.5% ≥ `frozen` in the *after* period, on the
   threshold-free metrics (TPR at 1% FPR and ROC-AUC). FPR at the threshold is left out: every labeling run aims
   at 1%, so their FPRs differ by less than the noise floor. A break counts only if the lower run beats the higher
   one with an interval that excludes zero; that is treated as a bug until shown otherwise.
3. **Gains follow the shock:** for `random` 2.5% vs `frozen`, the gain in TPR at 1% FPR *after* must exceed the
   gain *before* (the interval for the difference of the two period means must exclude zero, using a non-overlapping block bootstrap with blocks aligned to the 4-week update blocks, so no resampled block straddles two models). A
   pre-shock gain is not a bug (slow drift is plausible); it is reported as a finding.
4. **Shuffled labels hurt:** `shuffled_labels` must score below `random` at 2.5% on post-shock blocks.
5. **Calibration check:** for every labeling run, the realized FPR on each next block, with its Wilson interval,
   plotted against the 1% target; the spread is compared with the 0.45-point noise floor.
6. **Outside reference:** on weeks 53-64, the updated old model is compared with the model trained on weeks
   37-48 (`results/drift_horizon.csv`, `horizon_recent_zerodrift`): how much of that gap do updates close?
7. **Cause proven:** Part 1's intervention beats its random controls, as defined above.
8. **No leakage, by test:** rows used to update after block k come from blocks ≤ k - d; block k is scored before
   its rows enter any pool; no calibration row is ever trained on.
9. **Synthetic tests** (tiny data like `tests/test_drift_horizon.py`, with a label-carrying feature that switches
   at week 30): slices have exact sizes and never overlap; the calibration slice is identical across runs; seeds
   reproduce; `random` beats `frozen` after the switch and not before; `shuffled_labels` does worse than `random`;
   the intervention on the switched feature removes most of the synthetic jump.
10. The full suite still passes (58 tests today), the GPU test included.

## Outputs

- `results/continual_weekly.csv` (one row per run, share, delay, seed and week), `results/continual.csv`
  (one row per block, and the completion marker of a run), `results/continual_summary.csv`
  (the WP4 table), `results/continual_compare.csv` (paired comparisons), `results/continual_checks.csv`.
- Figures via `eval/plots.py` (`draw_all`): `continual.png` (malware caught at 1% FPR and clean files flagged,
  weeks 17-64, one line per main run), `label_budget.png` (post-shock FPR and TPR vs total labels per block,
  random vs uncertainty, with intervals), `calibration.png` (realized FPR vs target per block), plus Part 1's
  `drift_cause.png`.
- Config: a `drift_cause:` block and a new `continual:` block (start window, block_weeks, calibration_share,
  train_shares, threshold_blocks, min_benign, delay_blocks, finetune settings, replay, seeds).

CLI:

```
python -m eval.drift_cause
python -m train.continual                                    # every run in the table
python -m train.continual --runs random --shares 0.025 --seeds 42
python -m eval.continual_stats
```

## Build order and cost

1. Part 2 loop and tests (core; about 1 day with review).
2. Part 2 runs on the GPU (about 2 hours, LightGBM most of it) and statistics.
3. Part 1 cause analysis (about 1 day).
4. Figures, then the report's robustness section and the slides (separate steps).

Any step that turns out to cost more than a day is flagged to Nour before doing it.

## Docs to update in the same change

`train/README.md`, `eval/README.md`, `results/README.md`, `configs/config.yaml` comments, the main `README.md`
("planned next" line, once results exist), and `AGENT_LOG.md` (create it).

## Left to the builder

Function boundaries, how pools are stored (row indices per block), synthetic fixture details, progress output,
plot styling within the repo's look, how raw fields are flattened for the FP profile.

## Calls made by Claude (Nour to check)

- Calibration slice fixed at 2.5% for every run; the budget curve varies the training share (1-10%).
- Threshold from the latest 2 blocks' calibration slices, minimum 100 clean files.
- Placebo before the shock replaces the time-shuffle control (shuffling cannot show what was claimed: every week
  after 17 differs from weeks 1-12, so updates on shuffled data would still help).
- Intervention: neutralize to the weeks 1-12 mean; all 12 groups tested (stage A), then top-k columns inside
  the top group against 20 random k-column sets from that group (stage B).
- Statistics per week with a non-overlapping block bootstrap with blocks aligned to the 4-week update blocks, so no resampled block straddles two models; periods before = 17-24, after = 33-64;
  four primary comparisons, Holm-corrected on block-level p-values; everything else exploratory.
- Checks 2-3 use threshold-free metrics; FPR at the threshold is judged by the calibration check.
- Before/after windows for the cause analysis: weeks 1-12 vs 31-40.
- Replay of an equal number of week 1-12 files; fixed 3 epochs; LightGBM one seed.
