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
