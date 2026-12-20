# Agent log

## 2026-12-20 07:00 · Codex (GPT-6) · WP4 stream primitives
- **Changed:** Added stream primitives, Wilson interval and ten tests. Replaced the continual configuration.
- **Why:** Establish reproducible calibration and training inputs for the update loop.
- **Verify:** .venv/Scripts/python -m pytest -q passed all 68 tests.
- **Next:** Claude reviews Task 1.

## 2026-12-20 07:34 · Codex (GPT-6) · WP4 continual statistics
- **Changed:** Added continual summaries, paired comparisons, checks 2–6, CLI documentation, regression tests and the task report.
- **Why:** Quantify the effects of continual updates using paired weeks and four-week update blocks.
- **Verify:** .venv/Scripts/python -m pytest -q passed all 95 tests. The CLI also processed a snapshot of the real frozen run.
- **Next:** Controller reviews the implementation and runs the statistics after the remaining study inputs arrive.

## 2026-12-20 07:40 · Codex (GPT-6) · Task 4 review fixes
- **Changed:** Added invalid-metric and Holm validation, block-bootstrap regression coverage, aligned terminology in the spec and README, and appended the fix report.
- **Why:** Resolve the three first-round review findings.
- **Verify:** Targeted suite passed 17 tests. Full suite passed 99 tests.
- **Next:** Controller reviews and commits.

## 2026-12-20 15:09 · Codex (GPT-6) · Task 5 raw record helpers
- **Changed:** Added feature slices, streaming record reader, profile projection, tests, README ranges and Task 5 report.
- **Why:** Supply raw profile fields and feature column groups for drift-cause analysis.
- **Verify:** Four targeted tests passed after RED. Full pytest suite passed all 103 tests.
- **Next:** Claude to review before shipping.

## 2026-12-20 15:19 · Codex (GPT-6) · Task 6 frozen detector drift
- **Changed:** Added the drift-cause CLI, eleven tests, config block, evaluation guide and Task 6 report. Generated five local result files and cached the old-window LightGBM.
- **Why:** Test whether neutralizing the most shifted columns reduces the week-31 false-alarm jump while retaining recall.
- **Verify:** 114 tests passed. One real run took 157.9 seconds. The top five import columns removed 15.42% of excess FPR, above the 9.86% control cutoff, and improved recall by 2.55 points.
- **Next:** Controller reviews the partial-cause interpretation and commits the implementation.

## 2026-12-20 15:28 · Codex (GPT-6) · Task 6 review round 1
- **Changed:** Revised the profile count floor and generated findings, added cutoff and reporting tests, updated the eval README and appended the fix report.
- **Why:** Quantify the partial intervention effect, show control and ranking agreement, and explain missing file-property rows.
- **Verify:** 19 focused tests and 122 full-suite tests passed. One CUDA run took 109.2 seconds and reported 15.4% of the jump removed at k=5.
- **Next:** Controller reviews the fix and the same-week selection caveat.

## 2026-12-20 07:07 · Codex (GPT-6) · Task 2 continual update loop (entry added later from git history)
- **Changed:** train/continual.py loop that scores each four-week block before updating, plus run specs, and tests for recalibration and calibration-only rows.
- **Why:** Core of the WP4 study: score, then learn from the arrived slices.
- **Verify:** Commits 081fbe9 and 93fe6e7 with their tests passing.
- **Next:** Claude reviews and commits.

## 2026-12-20 07:28 · Codex (GPT-6) · Task 3 LightGBM learner, CLI and batch write (entry added later from git history)
- **Changed:** LightGBM retrain arm, command line options, and one batch write per run with block rows last.
- **Why:** A half-written run must not look complete, so block rows are the completion marker.
- **Verify:** Commits 55dc7f4 and 0f435da with their tests passing.
- **Next:** Claude reviews and commits.

## 2026-12-20 15:06 · Claude Code · Study runs on the .NET stream
- **Changed:** results/continual.csv, continual_weekly.csv and the first statistics tables.
- **Why:** Produce the WP4 numbers: frozen reference check, full stream run, LightGBM retrain.
- **Verify:** The frozen run matched the horizon reference with a gap of 0 files. The LightGBM retrain took 37 s.
- **Next:** Review the statistics before writing them up.

## 2026-12-20 15:40 · Codex (GPT-6) · Task 7 figures (entry added later from git history)
- **Changed:** eval/plots.py figures continual, label_budget, calibration and drift_cause, and their tests.
- **Why:** Show the study results in the report.
- **Verify:** Commits 94153d9, f782297 and 35978ac; figures render from the result CSVs.
- **Next:** Final review.

## 2026-12-20 15:40 · Claude Code · Reviews and commits of Tasks 1-7
- **Changed:** Reviewed each task's output against the spec and committed it in small commits.
- **Why:** Review gate before anything ships.
- **Verify:** Each commit built and passed its tests at the time.
- **Next:** Final-review fixes.

## 2026-12-20 16:00 · Claude Code (sonnet) · Final-review fix wave
- **Changed:** continual_stats (float noise as zero, `p_block` for Holm, before period never real, file_type, comparisons against threshold_only, check 5 per-seed spread), plots (file_type, first configured seed), drift_cause (in-sample wording, file_property presence line, `tpr_at_threshold`), READMEs, spec outputs, regenerated results and figures.
- **Why:** Fix the findings of the final review without retraining anything.
- **Verify:** Targeted tests, then the full suite; eval.continual_stats, eval.drift_cause and eval.plots rerun; four WP4 figures viewed.
- **Next:** Nour reviews the wording of the drift cause verdict and the main README summary.

## 2026-12-20 21:00 · Claude Code (opus) · Parked review issues fixed before the PR
- **Changed:** AGENT_LOG.md back to LF line endings; eval/continual_stats.py compare_all docstring now gives the real reason the before period is descriptive only; spec statistics section describes the block-level Holm test (p_block), the 1e-12 noise rule and the before-period rule
- **Why:** the three minors parked by the final re-review
- **Verify:** `.venv/Scripts/python -m pytest tests/test_continual_stats.py -q` -> 23 passed; no CR bytes in the committed log
- **Next:** Nour pushes feat/wp4-continual and opens the PR

## 2026-12-20 22:00 · Claude Code (sonnet) · Live progress for the continual run
- **Changed:** train/continual.py (plan line, per-combination header with time and ETA, per-block metric line and update time, weeks 33-64 headline per combination, fine-tune tqdm bar, final next-step hint); train/train_lgbm.py (`fit(..., leave=True)`, LightGBM refits pass `leave=False`); tests/test_continual.py (two print tests); train/README.md
- **Why:** the 2-hour run printed almost nothing for ZeroDrift arms and flooded the screen with a 500-round bar per LightGBM refit
- **Verify:** tests/test_continual.py and tests/test_train_lgbm.py pass; full suite run; printing reads already computed values, so numbers, RNG and CSV rows are untouched
- **Next:** Nour starts `python -m train.continual` and watches the terminal
