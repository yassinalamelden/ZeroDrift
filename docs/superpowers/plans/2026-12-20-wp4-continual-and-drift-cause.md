# WP4: Continual Updates and Drift Cause Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the test-then-update study of the old .NET ZeroDrift model (label-budget curve, label delay, controls, statistics) and the analysis that finds and proves the cause of the week-31 false-alarm jump.

**Architecture:** Pure stream logic (blocks, slices, label arrival, threshold) lives in `train/continual_stream.py`; `train/continual.py` runs one loop over a `Learner` (ZeroDrift fine-tuning or LightGBM retraining) and writes weekly and block rows; `eval/continual_stats.py` turns those rows into the WP4 table, paired comparisons and checks. Part 1 is `eval/drift_cause.py`, on top of `data/feature_groups.py` and `data/raw_records.py`. Figures are added to `eval/plots.py`.

**Tech Stack:** Python 3.11, PyTorch 2.16 (CUDA), LightGBM, NumPy, Polars, scikit-learn, SciPy (`scipy.stats.wilcoxon`), Matplotlib, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-20-continual-updates-design.md` (read it first; this plan argues from it).

## Global Constraints

- Reuse, never copy: `data.dataset.load_split/Split`, `data.preprocess.Scaler`, `models.checkpoint.load_checkpoint/save_checkpoint`, `models.resmlp.build_model`, `train.train_zerodrift.fit/predict`, `eval.evaluate.threshold_at_fpr/tpr_at_fpr/rates`, `train.train_lgbm.lgbm_params/CATEGORICAL/fit/predict`, `train.drift_horizon.window_config/test_parts`, `utils.results.log_metrics`, `utils.seed.set_seed`, `utils.config.load_config/apply_overrides/REPO_ROOT`, `scripts.download_data.week_of/unique_records`.
- The stream starts from the window `cfg["drift_horizon"][cfg["continual"]["start"]]` = old: train 1-12, val 13-16. Stream weeks 17-64, `block_weeks: 4`. Blocks never cross week 52/53.
- The feature scaler is never refitted: the start model's scaler is used for every scaled input.
- A label from block k is never used before block k is scored. Calibration rows never enter any training set.
- Every random draw uses `np.random.default_rng([seed, block_index, purpose])` with purpose 0 = calibration slice, 1 = random training slice, 2 = replay, 3 = label shuffle. So the calibration slice is identical across runs for a seed, and `random`/`lgbm_random` share training rows.
- Fine-tune settings come from `config.yaml` unchanged; nothing is tuned on weeks 17-64.
- Repo style: short functions with docstrings, plain names, config-driven, `--set KEY=VALUE` overrides, CSVs that rebuild report tables. Runs on an RTX 3060 (12 GB), 16 GB RAM.
- Never unpack raw zips to disk; never touch the EMBER2024-capa dataset.
- No AI attribution in commits. Small commits, one logical change each; every commit passes `python -m pytest`.
- Run everything with the project's venv: `.venv/Scripts/python -m pytest ...` (Windows, Git Bash).

## Review Focus

1. **A stream block where the calibration slice holds fewer than `min_benign` clean files** (small test data, or a smaller `calibration_share`): the threshold must stay where it was, not crash or jump. → test in Task 1 (`test_recalibrate_keeps_threshold_below_min_benign`) and Task 2 (`test_threshold_stays_with_too_few_calibration_files`).
2. **Rerunning `train.continual` for a subset of runs** after a full run: stats must use the newest rows per (run, share, delay, seed) and ignore stale ones, not average both. → Task 4 `test_latest_runs_drops_older_reruns`.
3. **`uncertainty` when many logits tie at the same distance to the threshold** (saturated scores): selection must still be deterministic for a seed and stay outside the calibration slice. → Task 1 `test_uncertainty_ties_are_deterministic`.
4. **Wilcoxon on all-zero differences** (two runs that score identically before any update, e.g. block 17-20): must return p = 1.0, not raise. → Task 4 `test_compare_identical_runs`.
5. **Raw zip records duplicated inside a weekly file** (the published archives list each file twice): the raw reader must yield each sha256 once, matching the processed arrays. → Task 5 `test_raw_records_yields_each_file_once`.

---

### Task 1: Stream primitives, config and Wilson interval

**Files:**
- Create: `train/continual_stream.py`, `tests/test_continual_stream.py`, `AGENT_LOG.md`
- Create: `eval/continual_stats.py` (only `wilson_interval` in this task)
- Modify: `configs/config.yaml` (replace the `continual:` block)

**Interfaces:**
- Produces:
  - `make_blocks(first: int, last: int, size: int) -> list[tuple[int, int]]` — consecutive `(first_week, last_week)` blocks; `ValueError` if the range does not split evenly or a block contains both 52 and 53.
  - `draw_slices(n: int, calibration_share: float, train_share: float, rule: str, seed: int, block: int, logits: np.ndarray | None = None, threshold: float | None = None) -> tuple[np.ndarray, np.ndarray]` — sorted int64 row indices `(calibration, training)` within the block. `n_cal = ceil(calibration_share * n)`; training is drawn from the other rows: `rule="none"` → empty; `"random"` → `ceil(train_share * n)` rows (capped at the rest); `"uncertainty"` → the `ceil(train_share * n)` rows with smallest `abs(logits - threshold)` (stable sort, ties by row index); `"all"` → every other row. Unknown rule → `ValueError`.
  - `arrived_blocks(k: int, delay: int) -> list[int]` — indices `0..k-delay` (empty if negative).
  - `recalibrate(benign_scores: np.ndarray, current: float, fpr: float, min_benign: int) -> float` — `threshold_at_fpr(benign_scores, fpr)` if `len(benign_scores) >= min_benign`, else `current`.
  - `eval.continual_stats.wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]` — Wilson score interval for k successes out of n; `(0.0, 1.0)` when n = 0.

- [ ] **Step 1: Write the failing tests** in `tests/test_continual_stream.py`

```python
def test_blocks_cover_the_stream_and_never_cross_the_file_boundary():
    b = make_blocks(17, 64, 4)
    assert b[0] == (17, 20) and b[-1] == (61, 64) and len(b) == 12
    with pytest.raises(ValueError):
        make_blocks(49, 56, 8)   # 49-56 contains 52 and 53
    with pytest.raises(ValueError):
        make_blocks(17, 63, 4)

def test_slices_have_exact_sizes_and_never_overlap():
    cal, tr = draw_slices(20_000, 0.025, 0.05, "random", seed=42, block=3)
    assert len(cal) == 500 and len(tr) == 1000 and not set(cal) & set(tr)

def test_calibration_slice_is_the_same_for_every_rule():
    logits = np.random.default_rng(0).normal(size=1000)
    cals = [draw_slices(1000, 0.025, 0.05, r, 42, 5, logits, 0.0)[0] for r in ("none", "random", "uncertainty", "all")]
    assert all(np.array_equal(cals[0], c) for c in cals)

def test_same_seed_same_rows_other_seed_other_rows():
    a = draw_slices(1000, 0.025, 0.05, "random", 42, 1)
    assert all(np.array_equal(x, y) for x, y in zip(a, draw_slices(1000, 0.025, 0.05, "random", 42, 1)))
    assert not np.array_equal(a[1], draw_slices(1000, 0.025, 0.05, "random", 43, 1)[1])

def test_uncertainty_picks_closest_to_threshold_outside_calibration():
    logits = np.arange(100, dtype=float)          # distance to threshold 50 is |i - 50|
    cal, tr = draw_slices(100, 0.1, 0.1, "uncertainty", 42, 0, logits, 50.0)
    rest = np.setdiff1d(np.arange(100), cal)
    expected = rest[np.argsort(np.abs(logits[rest] - 50.0), kind="stable")][:10]
    assert np.array_equal(tr, np.sort(expected))

def test_uncertainty_ties_are_deterministic():
    logits = np.full(200, 3.0)
    a = draw_slices(200, 0.1, 0.1, "uncertainty", 7, 2, logits, 3.0)
    b = draw_slices(200, 0.1, 0.1, "uncertainty", 7, 2, logits, 3.0)
    assert np.array_equal(a[1], b[1]) and not set(a[0]) & set(a[1])

def test_all_takes_every_row_outside_calibration():
    cal, tr = draw_slices(400, 0.025, 0.0, "all", 42, 0)
    assert len(cal) + len(tr) == 400

def test_arrived_blocks_respects_delay():
    assert arrived_blocks(3, 0) == [0, 1, 2, 3]
    assert arrived_blocks(3, 1) == [0, 1, 2]
    assert arrived_blocks(0, 1) == []

def test_recalibrate_keeps_threshold_below_min_benign():
    assert recalibrate(np.arange(50.0), current=9.9, fpr=0.01, min_benign=100) == 9.9
    assert recalibrate(np.arange(1000.0), current=9.9, fpr=0.01, min_benign=100) == threshold_at_fpr(np.arange(1000.0), 0.01)

def test_wilson_interval_matches_known_values():
    lo, hi = wilson_interval(5, 500)
    assert lo == pytest.approx(0.00427, abs=1e-4) and hi == pytest.approx(0.02320, abs=1e-4)
    assert wilson_interval(0, 0) == (0.0, 1.0)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_continual_stream.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'train.continual_stream'`

- [ ] **Step 3: Implement the four functions** in `train/continual_stream.py` and `wilson_interval` in `eval/continual_stats.py`, with the signatures above and the rng rule from Global Constraints (`default_rng([seed, block, 0])` for calibration, `[seed, block, 1]` for random training).

- [ ] **Step 4: Replace the `continual:` block in `configs/config.yaml`** (drops `enabled` and `pseudo_label_threshold`):

```yaml
continual:                   # WP4: test-then-update the old model (drift_horizon.old), see docs/superpowers/specs
  start: old                 # drift_horizon window the stream starts from
  stream_weeks: [17, 64]
  block_weeks: 4
  calibration_share: 0.025   # random, only sets the threshold, never trained on; same rows in every run
  train_shares: [0.01, 0.025, 0.05, 0.10]   # budget curve for random and uncertainty
  main_share: 0.025          # share for the delay, shuffled-label and LightGBM runs
  threshold_blocks: 2        # threshold from the calibration slices of the latest arrived blocks
  min_benign: 100            # keep the old threshold below this many clean calibration files
  finetune_epochs: 3
  finetune_lr: 1.0e-4
  finetune_batch_size: 256
  replay: true               # mix in as many files from the start window's training weeks
  seeds: [42, 43, 44]
```

- [ ] **Step 5: Run the new tests and the full suite**

Run: `.venv/Scripts/python -m pytest -q`
Expected: all pass (58 existing + 10 new). `apply_overrides` tests still pass with the new keys.

- [ ] **Step 6: Create `AGENT_LOG.md`** with the header line `# Agent log` and the first entry in the format of the global AGENTS.md (task, Changed, Why, Verify, Next).

- [ ] **Step 7: Commit**

```bash
git add train/continual_stream.py eval/continual_stats.py tests/test_continual_stream.py configs/config.yaml AGENT_LOG.md
git commit -m "Add continual stream primitives and config"
```

---

### Task 2: The update loop with ZeroDrift

**Files:**
- Create: `train/continual.py`, `tests/conftest.py`, `tests/test_continual.py`

**Interfaces:**
- Consumes: Task 1 functions; `load_checkpoint`, `save_checkpoint`, `build_model`, `train_zerodrift.fit`, `window_config`, `threshold_at_fpr`, `tpr_at_fpr`, `rates`, `wilson_interval`.
- Produces:
  - `@dataclass(frozen=True) class RunSpec: name: str; model: str; rule: str; updates: bool; recalibrate: bool; delay: int = 0; shuffle_labels: bool = False` (`model` is `"zerodrift"` or `"lgbm"`).
  - `RUNS: dict[str, RunSpec]` with exactly: `frozen` (none, no update, no recalibrate), `threshold_only` (none, no update, recalibrate), `random`, `uncertainty`, `all_labels` (rule `all`), `random_delay1`, `uncertainty_delay1` (delay 1), `shuffled_labels` (random, shuffle), `lgbm_random` (model lgbm, random).
  - `run_shares(cfg: dict, spec: RunSpec) -> list[float]` — `random`/`uncertainty`: `train_shares`; `all_labels`: `[1 - calibration_share]`; `frozen`/`threshold_only`: `[0.0]`; others: `[main_share]`.
  - `start_config(cfg: dict) -> dict` — `window_config(cfg, cfg["drift_horizon"][cfg["continual"]["start"]])`.
  - `@dataclass class Stream: blocks: list[tuple[int, int]]; splits: list[Split]`; `load_stream(cfg: dict) -> Stream` — one `Split` per block (weeks ≤ 52 read as `"val"` with `val_weeks` set to the block, ≥ 53 as `"test"` with `test_weeks` set), raw features memory-mapped.
  - `load_start_model(cfg: dict, device: str) -> tuple[ZeroDrift, Scaler, float]` — loads `checkpoints/<file_type>/old_window.pt` (path from `cfg["paths"]["checkpoints"]`); if missing, trains it with `train_zerodrift.fit` on the start window (scaler fitted on its training weeks) and saves it with `save_checkpoint`. Returns the model in eval mode, its scaler, and the 1% FPR threshold recomputed on the start window's validation weeks.
  - `predict_array(model: ZeroDrift, X_scaled: np.ndarray, device: str, batch: int = 4096) -> np.ndarray` — float64 logits in row order.
  - `class Learner(Protocol): def score(self, X_raw: np.ndarray) -> np.ndarray; def update(self, X_raw: np.ndarray, y: np.ndarray, seed: int, block: int) -> None`.
  - `class ZeroDriftLearner(Learner)`: `__init__(self, cfg: dict, model: ZeroDrift, scaler: Scaler, device: str, replay: Split | None)`; `update` fine-tunes on the given pool plus `min(len(pool), len(replay))` replay rows drawn with `default_rng([seed, block, 2])` (no replay if `replay` is None or `continual.replay` is false): AdamW (`lr=finetune_lr`, `weight_decay=train.weight_decay`), `finetune_epochs`, batch `finetune_batch_size`, shuffled with the seed, balanced `pos_weight` as in `train_zerodrift.fit`, AMP on CUDA, model left in eval mode.
  - `week_rows(y: np.ndarray, week: np.ndarray, scores: np.ndarray, threshold: float) -> list[dict]` and `block_row(y, scores, threshold) -> dict` — keys `tpr_at_1fpr, tpr_at_01fpr, roc_auc, threshold, tpr, fpr, fpr_low, fpr_high, f1` (+ `week` for weekly rows); `fpr_low/high` from `wilson_interval`.
  - `run_stream(cfg: dict, spec: RunSpec, share: float, seed: int, stream: Stream, learner: Learner, threshold: float, trace: list | None = None) -> tuple[list[dict], list[dict]]` — returns `(block_rows, week_rows)`, each row also carrying `run, share, delay, seed, block` (`"17-20"`) and `labels_used` (cumulative calibration + training rows drawn so far). Order per block k: score block k with the learner (append `{"event": "score", "block": k}` to `trace`), draw slices (uncertainty uses these logits and the current threshold), then if `spec.updates` and any blocks have arrived: pool = training rows of `arrived_blocks(k, delay)`; labels permuted with `default_rng([seed, k, 3])` when `shuffle_labels`; `learner.update(...)`; append `{"event": "update", "block": k, "pool": set of (block, row), "calibration": set of (block, row) used for the threshold}`. If `spec.recalibrate`: threshold = `recalibrate` on the learner's scores of the clean calibration rows of the latest `threshold_blocks` arrived blocks.

- [ ] **Step 1: Write the shared synthetic fixture** `stream_cfg` in `tests/conftest.py`: the real config on tiny data like `tests/test_drift_horizon.py` (weeks 1-64, 100 rows per week, half malware, 710 columns, columns `[2, 3, 4, 5, 6, 701, 702]` small integers, column 10 carries the label in weeks ≤ 30, column 11 after). Overrides: paths into `tmp_path` (processed, results, checkpoints), `model.block_dims=[16]`, `embedding_dim=8`, `train.epochs=8`, `batch_size=64`, `lr=0.01`, `continual.calibration_share=0.2`, `train_shares=[0.2]`, `main_share=0.2`, `min_benign=20`, `finetune_epochs=5`, `finetune_lr=0.01`, `finetune_batch_size=32`, `seeds=[42]`, `lgbm.rounds=10`, `lgbm.params.num_threads=2`, `min_data_in_leaf=10`.

- [ ] **Step 2: Write the failing tests** in `tests/test_continual.py`

```python
def test_start_model_is_trained_and_saved_when_missing(stream_cfg): ...
    # load_start_model on CPU creates checkpoints/Dot_Net/old_window.pt; a second call loads it and returns the same threshold

def test_frozen_matches_scoring_the_start_model_directly(stream_cfg):
    # run_stream with RUNS["frozen"]: every weekly row equals week_rows() on predict_array of the start model,
    # with the validation threshold, for weeks 17-64

def test_no_label_is_used_before_its_block_is_scored(stream_cfg):
    trace = []
    run_stream(cfg, RUNS["random_delay1"], 0.2, 42, stream, learner, thr, trace)
    scored = set()
    for e in trace:
        if e["event"] == "score": scored.add(e["block"])
        else:
            assert all(b in scored and b <= e["block"] - 1 for b, _ in e["pool"] | e["calibration"])
            assert not e["pool"] & {r for t in trace if t["event"] == "update" for r in t["calibration"]}

def test_random_beats_frozen_after_the_switch_and_not_before(stream_cfg):
    # mean tpr_at_1fpr over weeks 33-64: random > frozen + 0.1; over weeks 17-28: |random - frozen| < 0.05

def test_shuffled_labels_do_worse_than_random(stream_cfg):
    # mean tpr_at_1fpr over weeks 33-64: shuffled_labels < random

def test_threshold_stays_with_too_few_calibration_files(stream_cfg):
    # with continual.min_benign = 10**6, threshold_only keeps the validation threshold in every row

def test_same_seed_gives_identical_rows(stream_cfg):
    # two run_stream calls of RUNS["uncertainty"], seed 42, fresh learners from the same start model -> equal rows
```

Fill in each body with real assertions as described in its comment; build learners from `load_start_model(stream_cfg, "cpu")` and `ZeroDriftLearner(..., replay=load_split(start_config(stream_cfg), "train"))`, each test with a fresh deep copy of the model.

- [ ] **Step 3: Run them to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_continual.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'train.continual'`

- [ ] **Step 4: Implement** the interfaces above in `train/continual.py` (no CLI yet).

- [ ] **Step 5: Run the tests and the full suite**

Run: `.venv/Scripts/python -m pytest -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add train/continual.py tests/conftest.py tests/test_continual.py
git commit -m "Add the continual update loop for ZeroDrift"
```

---

### Task 3: LightGBM learner, command line, outputs and the frozen check

**Files:**
- Modify: `train/continual.py`, `tests/test_continual.py`, `train/README.md`, `results/README.md`

**Interfaces:**
- Consumes: Task 2 (`RUNS`, `run_shares`, `run_stream`, `load_stream`, `load_start_model`, `ZeroDriftLearner`), `train_lgbm.lgbm_params/CATEGORICAL/fit/predict`, `log_metrics`.
- Produces:
  - `class LgbmLearner(Learner)`: `__init__(self, cfg: dict, base: Split, val: Split)`; at construction it trains the start LightGBM on `base` (weeks 1-12) with `train_lgbm.fit`; `update` retrains from scratch on `base` plus the pool (stacked raw rows), validation `val` monitored only; `score` = `train_lgbm.predict`. Before the first full run, time one retrain on the real data; if it takes much more than 5 minutes, switch `update` to continue from the current booster with `init_model` and 50 extra rounds, and note it in `train/README.md`.
  - `check_frozen(cfg: dict, week_rows: list[dict]) -> int` — the largest gap, in files, between the `frozen` weekly `tpr_at_1fpr`/`fpr` and `results/weekly/<file_type>/horizon_old_zerodrift.csv` (converted with each week's malware/clean counts).
  - `main()` — `python -m train.continual [--runs NAME ...] [--shares S ...] [--seeds N ...] [--set KEY=VALUE ...]`; defaults: every run in `RUNS`, each run's `run_shares`, `continual.seeds` (`frozen` always seed 42 only; `lgbm_random` only `seeds[0]`). One `started` timestamp per invocation. Appends block rows to `results/continual.csv` and weekly rows to `results/continual_weekly.csv` via `log_metrics(path, run, row, file_type=..., started=..., share=..., delay=..., seed=...)`. When `frozen` runs on the full stream, prints `check_frozen` and exits with an error if it is above 2 files.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_continual.py`)

```python
def test_lgbm_random_uses_the_same_training_rows_as_random(stream_cfg): ...
    # trace both runs (seed 42, share 0.2): the "pool" sets of every update event are equal

def test_main_writes_block_and_weekly_rows(stream_cfg, monkeypatch, tmp_path):
    # run main with --runs frozen random --seeds 42 (monkeypatch load_config, sys.argv)
    # continual.csv: 12 rows for frozen + 12 for random; continual_weekly.csv: 48 + 48;
    # columns include run, share, delay, seed, block, started, tpr_at_1fpr, fpr, fpr_low, fpr_high, labels_used

def test_main_filters_by_shares(stream_cfg, monkeypatch):
    # --runs random --shares 0.2 writes only share 0.2 rows

def test_check_frozen_counts_files(stream_cfg, tmp_path):
    # a reference CSV equal to the rows -> 0; one week's fpr off by 2 clean files -> 2
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_continual.py -v`
Expected: the four new tests FAIL (`LgbmLearner`, `main`, `check_frozen` not defined).

- [ ] **Step 3: Implement** `LgbmLearner`, `check_frozen` and `main` in `train/continual.py`.

- [ ] **Step 4: Run the tests and the full suite**

Run: `.venv/Scripts/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Update docs:** `train/README.md` (row for `continual.py`: owner Nour, what it runs, the CLI lines; drop "planned"), `results/README.md` (`continual.csv`, `continual_weekly.csv`; note that reruns append and `continual_stats` keeps the newest `started` per run).

- [ ] **Step 6: Commit**

```bash
git add train/continual.py tests/test_continual.py train/README.md results/README.md
git commit -m "Add LightGBM learner and command line for continual runs"
```

---

### Task 4: Statistics, comparisons and checks

**Files:**
- Modify: `eval/continual_stats.py`, `eval/README.md`
- Create: `tests/test_continual_stats.py`

**Interfaces:**
- Consumes: the CSV columns produced by Task 3.
- Produces (all in `eval/continual_stats.py`):
  - `PERIODS = {"before": (17, 24), "after": (33, 64), "all": (17, 64)}`; `METRICS = ("tpr_at_1fpr", "tpr_at_01fpr", "roc_auc", "fpr", "f1")`; `Key = tuple[str, float, int]` (run, share, delay).
  - `latest_runs(rows: pl.DataFrame) -> pl.DataFrame` — keeps, for each (run, share, delay, seed), only the rows with the newest `started`.
  - `seed_mean(weekly: pl.DataFrame, key: Key) -> pl.DataFrame` — one row per week, metrics averaged over seeds.
  - `summarize(weekly: pl.DataFrame) -> pl.DataFrame` — one row per (run, share, delay, period): for each metric, mean and std over seeds of the per-seed weekly mean; `labels_total` (largest `labels_used`); `seeds`.
  - `block_bootstrap(diff: np.ndarray, block: int = 4, n: int = 10_000, seed: int = 0) -> tuple[float, float]` — 95% interval of the mean, resampling whole consecutive blocks of `block` weeks (`len(diff)` must be a multiple of `block`).
  - `compare(weekly: pl.DataFrame, a: Key, b: Key, metric: str, period: str) -> dict` — `{"diff", "ci_low", "ci_high", "p_wilcoxon", "weeks"}` on weekly `seed_mean(a) - seed_mean(b)`; `p_wilcoxon = 1.0` when every difference is zero.
  - `PRIMARY: list[tuple[Key, Key, str, str]]` — exactly the four comparisons from the spec, with keys `("random", 0.025, 0)`, `("frozen", 0.0, 0)`, `("uncertainty", 0.025, 0)`, `("random_delay1", 0.025, 1)`.
  - `holm(p: list[float]) -> list[float]` — Holm-adjusted p-values, capped at 1, in input order.
  - `compare_all(weekly: pl.DataFrame) -> pl.DataFrame` — the four primary rows (with `p_holm`, `primary=True`) plus exploratory rows (`primary=False`, no `p_holm`): every run/share/delay vs `frozen`, `uncertainty` vs `random` per share, each `_delay1` vs its no-delay run, `shuffled_labels` vs `random` 0.025, `lgbm_random` vs `random` 0.025; metrics `tpr_at_1fpr` and `fpr`; periods `before` and `after`. Each row has `a, b, metric, period, diff, ci_low, ci_high, p_wilcoxon, real` (`real` = interval excludes zero, and `p_holm < 0.05` for primary rows).
  - `run_checks(weekly: pl.DataFrame, results: Path) -> pl.DataFrame` — rows `check, passed, detail` for spec checks 2 (order on `tpr_at_1fpr` and `roc_auc`, after: a break is only a failure when its interval excludes zero), 3 (gain after minus gain before for random 0.025 vs frozen on `tpr_at_1fpr`, intervals by resampling blocks within each period, passed when the interval excludes zero and the difference is positive), 4 (`shuffled_labels` below `random` 0.025 after), and 5 (calibration, `passed` empty: share of weeks whose Wilson interval contains 0.01, and std of weekly realized FPR next to the noise floor 0.0045, per labeling run), and 6 (outside reference, `passed` empty: on weeks 53-64, mean `tpr_at_1fpr` of `frozen`, `random` 0.025 and `all_labels` next to `results/weekly/<file_type>/horizon_recent_zerodrift.csv`, and the share of the frozen-to-recent gap each run closes). `run_checks` takes `results: Path` as a second argument for that file.
  - `main()` — `python -m eval.continual_stats`: reads `results/continual_weekly.csv`, applies `latest_runs`, writes `results/continual_summary.csv`, `results/continual_compare.csv`, `results/continual_checks.csv` (overwritten each run, not appended), prints the primary comparisons and the checks.

- [ ] **Step 1: Write the failing tests** in `tests/test_continual_stats.py`, on hand-made weekly frames (weeks 17-64, two seeds):

```python
def test_latest_runs_drops_older_reruns():   # same key twice with different started -> only the newer rows remain
def test_summarize_means_and_stds_over_seeds():   # seed values 0.8 and 0.9 every week -> mean 0.85, std 0.0707 (ddof=1)
def test_block_bootstrap_contains_true_mean_and_needs_whole_blocks():
    lo, hi = block_bootstrap(np.full(32, 0.1)); assert lo == hi == pytest.approx(0.1)
    with pytest.raises(ValueError): block_bootstrap(np.ones(30))
def test_compare_detects_a_real_gain():   # a = b + 0.05 + small noise after week 33 -> diff ~0.05, ci_low > 0
def test_compare_identical_runs():   # a == b -> diff 0, ci (0, 0), p_wilcoxon 1.0, real False
def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03, 0.2]) == pytest.approx([0.04, 0.09, 0.09, 0.2])
def test_compare_all_has_four_primary_rows():   # primary column sums to 4 and p_holm present only there
def test_checks_flag_an_order_break_only_when_significant():   # frozen above random by noise -> passed; by 0.1 every week -> failed
def test_check_6_reports_the_share_of_the_gap_closed(tmp_path):   # recent 0.95, frozen 0.85, random 0.90 on weeks 53-64 -> 0.5
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_continual_stats.py -v`
Expected: FAIL with `ImportError` for the new names.

- [ ] **Step 3: Implement** the interfaces above in `eval/continual_stats.py` (Wilcoxon from `scipy.stats.wilcoxon`; bootstrap rng `np.random.default_rng(seed)`).

- [ ] **Step 4: Run the tests and the full suite**

Run: `.venv/Scripts/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Update `eval/README.md`:** a section for `continual_stats.py` (periods, primary comparisons, the three CSVs, how to read `real`).

- [ ] **Step 6: Commit**

```bash
git add eval/continual_stats.py tests/test_continual_stats.py eval/README.md
git commit -m "Add statistics and checks for the continual study"
```

---

### Task 5: Feature groups and raw records

**Files:**
- Create: `data/feature_groups.py`, `data/raw_records.py`, `tests/test_raw_records.py`
- Modify: `data/README.md`

**Interfaces:**
- Consumes: `thrember.PEFeatureExtractor`, `scripts.download_data.week_of/unique_records`.
- Produces:
  - `feature_groups() -> dict[str, slice]` — column ranges in thrember's order from `PEFeatureExtractor().features` (`.name`, `.dim`); asserts the total is 2568. Cached.
  - `raw_records(cfg: dict, weeks: tuple[int, int], sha256: set[str] | None = None) -> Iterator[dict]` — reads `<data_root>/<file_type>_train.zip` for weeks ≤ 52 and `_test.zip` for weeks ≥ 53, only members whose `week_of` is in range, each file once (`unique_records`), only the given sha256 when set.
  - `flatten(record: dict) -> dict[str, list[str]]` — fields for the FP profile: `import_dll` (lower-case DLL names), `section_name`, `signed` (`"yes"` if `authenticode.num_certs > 0` else `"no"`), `machine`, `subsystem`, `linker_version`, `size_bucket` (`f"2^{int(log2(size))}"`), `av_detections` (the positive count from `detection_ratio` "k/n", as text), `file_property`, `caps_namespace` (top level of each `caps[].Namespace`). Read the exact header key paths from one real record before coding (`data/raw/Dot_Net_train.zip`); a missing field gives an empty list.

- [ ] **Step 1: Write the failing tests** in `tests/test_raw_records.py`:

```python
def test_feature_groups_cover_every_column_in_order():
    g = feature_groups()
    assert list(g)[:2] == ["general", "histogram"] and g["general"] == slice(0, 7)
    assert sum(s.stop - s.start for s in g.values()) == 2568 and len(g) == 12

def test_raw_records_yields_each_file_once(tmp_path):   # a tiny zip with two weekly members, one record listed twice -> yielded once
def test_raw_records_filters_weeks_and_sha(tmp_path):   # only the wanted week and sha256 come back
def test_flatten_reads_the_profile_fields():   # a hand-made record -> expected lists, e.g. {"av_detections": ["3"], "signed": ["no"]}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_raw_records.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement** both modules.

- [ ] **Step 4: Run the tests and the full suite**

Run: `.venv/Scripts/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Update `data/README.md`:** the 12 feature groups and the raw-record reader (read from the zips, never unpacked).

- [ ] **Step 6: Commit**

```bash
git add data/feature_groups.py data/raw_records.py tests/test_raw_records.py data/README.md
git commit -m "Add feature groups and a raw record reader"
```

---

### Task 6: Drift cause analysis

**Files:**
- Create: `eval/drift_cause.py`, `tests/test_drift_cause.py`
- Modify: `configs/config.yaml` (add `drift_cause:`), `eval/README.md`

**Interfaces:**
- Consumes: Task 5; `continual.load_start_model/start_config/predict_array` (Task 2); `train_lgbm.prepare/fit/predict`; `load_split`; `threshold_at_fpr`, `tpr_at_fpr`, `rates`.
- Config:

```yaml
drift_cause:                 # WP4 part 1: why the old model ages in week 31
  before: [1, 12]            # reference weeks (the start window's training weeks)
  after: [31, 40]            # weeks after the shock
  baseline: [17, 24]         # weeks where the frozen model is still at about 1% FPR
  top_k: [5, 20, 50]
  n_controls: 20
  max_tpr_drop: 0.05
  domain_rounds: 100
```

- Produces (all in `eval/drift_cause.py`; every function that needs groups takes `groups: dict[str, slice]` so tests can pass a small layout):
  - `fp_profile(fp: list[dict], ref: list[dict], top: int = 15) -> pl.DataFrame` — from `flatten`; per field, the `top` values by lift; columns `field, value, count_fp, share_fp, count_ref, share_ref, lift` (`lift = share_fp / max(share_ref, 1/len(ref))`).
  - `column_psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> np.ndarray` — per column, quantile bins from `ref`, shares clipped at 1e-4; NaN for columns constant in `ref`.
  - `group_shift(ref: np.ndarray, cur: np.ndarray, groups) -> dict[str, float]` — mean of non-NaN `column_psi` per group.
  - `domain_classifier(old: np.ndarray, new: np.ndarray, groups, seed: int, rounds: int) -> tuple[float, dict[str, float]]` — 5-fold LightGBM (old = 0, new = 1), mean AUC and gain importance summed per group (normalized to sum 1).
  - `shap_by_group(booster, X: np.ndarray, groups) -> dict[str, float]` — mean of `predict(X, pred_contrib=True)` per group (bias column dropped).
  - `neutralize(X_scaled: np.ndarray, cols: np.ndarray) -> np.ndarray` — copy with those columns set to 0.
  - `fraction_removed(fpr_shock: float, fpr_neutral: float, fpr_before: float) -> float`.
  - `stage_a(score: Callable[[np.ndarray], np.ndarray], X_after: np.ndarray, y_after: np.ndarray, threshold: float, fpr_before: float, groups) -> pl.DataFrame` — one row per group: `group, fpr, tpr_at_1fpr, fraction_removed, tpr_drop`.
  - `stage_b(score, X_after, y_after, threshold, fpr_before, cols: np.ndarray, col_psi: np.ndarray, top_k: list[int], n_controls: int, seed: int) -> pl.DataFrame` — rows `kind ("top"|"random"), k, control, fpr, tpr_at_1fpr, fraction_removed, tpr_drop`; random sets drawn from the group's non-constant columns with `default_rng([seed, k, control])`.
  - `verdict(stage_b: pl.DataFrame, max_tpr_drop: float) -> dict` — `{"proven": bool, "k": int | None, "fraction": float | None, "control_p95": float | None}`: proven when some k has top fraction above the 95th percentile of its controls and `tpr_drop <= max_tpr_drop` (smallest such k reported).
  - `main()` — `python -m eval.drift_cause`: frozen ZeroDrift from `load_start_model`; old LightGBM cached at `checkpoints/<file_type>/lgbm_old_window.model` (trained with `train_lgbm.fit` on the start window if missing); false alarms = clean files of `after` weeks with logit above the validation threshold; raw records of those and of a seeded sample of 5,000 clean `before` files; writes `results/drift_cause/fp_profile.csv`, `group_shift.csv` (columns `group, psi_clean, psi_malware, domain_gain, shap_fp_minus_ref`, plus the domain AUC in a header row or a separate `domain_auc` column), `intervention_groups.csv`, `intervention_columns.csv`, and `findings.md` (numbers only, filled from those tables: FPR before/shock, the top raw values, the group ranking, stage A, stage B, the verdict sentence "proven"/"not proven").

- [ ] **Step 1: Write the failing tests** in `tests/test_drift_cause.py` (synthetic: a 3-group layout over 30 columns, `{"a": slice(0,10), "b": slice(10,20), "c": slice(20,30)}`, where group b's columns shift in clean files after the switch):

```python
def test_column_psi_is_zero_for_same_data_and_large_for_a_shift(): ...
def test_group_shift_ranks_the_shifted_group_first(): ...
def test_domain_classifier_finds_the_shifted_group(): ...           # AUC > 0.9, top gain group "b"
def test_neutralize_copies_and_zeroes_only_those_columns(): ...
def test_fraction_removed_known_values():
    assert fraction_removed(0.06, 0.015, 0.01) == pytest.approx(0.9)
def test_stage_a_and_b_prove_the_planted_cause(): ...
    # score = a fixed linear scorer that flags clean files whose group-b columns are large;
    # stage_a: group b has the largest fraction_removed; stage_b top-5 beats all controls; verdict()["proven"] is True
def test_verdict_rejects_when_tpr_collapses(): ...                  # a stage_b table with tpr_drop 0.2 -> not proven
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_drift_cause.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement** `eval/drift_cause.py` and add the config block.

- [ ] **Step 4: Run the tests and the full suite**

Run: `.venv/Scripts/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Update `eval/README.md`:** a section for `drift_cause.py` (steps, outputs, when a cause counts as proven).

- [ ] **Step 6: Commit**

```bash
git add eval/drift_cause.py tests/test_drift_cause.py configs/config.yaml eval/README.md
git commit -m "Add drift cause analysis with an intervention test"
```

---

### Task 7: Figures

**Files:**
- Modify: `eval/plots.py`, `tests/test_plots.py`

**Interfaces:**
- Consumes: `results/continual_weekly.csv`, `results/continual_summary.csv`, `results/drift_cause/group_shift.csv`, `results/drift_cause/intervention_groups.csv`; `continual_stats.latest_runs/seed_mean`.
- Produces (each returns `None` when its CSV is missing, so `draw_all` still works before the runs):
  - `continual_lines(results: Path) -> plt.Figure | None` — two panels like `drift_year` ("Malware caught at 1% FPR", "Clean files flagged at the run's threshold"), weeks 17-64, lines for `frozen`, `threshold_only`, `random` 2.5%, `uncertainty` 2.5%, `all_labels`, `lgbm_random` (seed means), target line at 1%, the shock week 31 marked.
  - `label_budget(results: Path) -> plt.Figure | None` — x: total labels per block (calibration + training share, as %), y: *after*-period `tpr_at_1fpr` (left) and `fpr` (right), random vs uncertainty, error bars = std over seeds; `frozen` and `all_labels` as horizontal reference lines.
  - `calibration(results: Path) -> plt.Figure | None` — weekly realized FPR with its Wilson band for `threshold_only` and `random` 2.5% (seed 42), the 1% target, and the ±0.45-point noise floor band.
  - `drift_cause_bars(results: Path) -> plt.Figure | None` — left: clean-file PSI per group; right: stage A fraction of the jump removed per group.
  - `draw_all` adds `continual`, `label_budget`, `calibration`, `drift_cause` when their figure is not None.

- [ ] **Step 1: Write the failing tests** in `tests/test_plots.py`: change `test_every_figure_is_built_from_the_saved_results` to assert the 8 existing names are always in the output (instead of `len(paths) == 8`); add `test_new_figures_need_their_results(tmp_path)` (an empty results folder → the four functions return None) and `test_new_figures_from_small_results(tmp_path)` (write tiny `continual_weekly.csv`, `continual_summary.csv` and the two drift-cause CSVs in tmp_path → `draw_all` writes all 12 PNGs, each over 10 kB).

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/Scripts/python -m pytest tests/test_plots.py -v`
Expected: the two new tests FAIL.

- [ ] **Step 3: Implement** the four figure functions in the module's existing style (`STYLE`, colors, `PercentFormatter`) and extend `draw_all`.

- [ ] **Step 4: Run the tests and the full suite**

Run: `.venv/Scripts/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add eval/plots.py tests/test_plots.py
git commit -m "Add figures for continual updates and the drift cause"
```

---

## After the tasks: runs and verification (Claude, on Nour's GPU)

Not code tasks; each step records its result in `AGENT_LOG.md`.

1. **Time one LightGBM retrain** on the real data (Task 3's rule decides `init_model` or not).
2. `python -m train.continual --runs frozen` → `check_frozen` must print 0-2 files (expected 0: the checkpoint already matched exactly on 2026-12-20).
3. `python -m train.continual` (all runs; about 2 hours) → `python -m eval.continual_stats` → read `continual_checks.csv`. A failed check 2 or 4 stops everything for investigation; check 3 failing is reported as a finding.
4. `python -m eval.drift_cause` → read `findings.md` and the verdict.
5. `python -m eval.plots` → the 4 new figures in `report/figures/`.
6. Full test suite; commit the result CSVs and figures in their own commit (`Add WP4 results and figures`); update the main `README.md` line "Continual updates ... are planned next" with the headline numbers.
7. Hand-off to Nour: walkthrough of each module, then the report's robustness section and the slides (separate plan).
