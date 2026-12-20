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
