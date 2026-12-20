"""Compare continual updates on the same calendar weeks.

First average each week's scores across seeds. Subtract the two runs week by
week so easy and difficult weeks are paired. We use a non-overlapping block bootstrap with blocks aligned to the
4-week update blocks, so no resampled block straddles two models.
Wilcoxon ranks weekly differences and does not account for this dependence.
Holm adjusts the primary p-values for testing several claims together.
"""
import json
from math import sqrt
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import wilcoxon

PERIODS = {"before": (17, 24), "after": (33, 64), "all": (17, 64)}
METRICS = ("tpr_at_1fpr", "tpr_at_01fpr", "roc_auc", "fpr", "f1")
Key = tuple[str, float, int]
GROUP = ["run", "share", "delay"]
FROZEN = ("frozen", 0.0, 0)
RANDOM = ("random", 0.025, 0)
ALL_LABELS = ("all_labels", 0.975, 0)
TPR = "tpr_at_1fpr"
PRIMARY: list[tuple[Key, Key, str, str]] = [
    (RANDOM, FROZEN, TPR, "after"),
    (RANDOM, FROZEN, "fpr", "after"),
    (("uncertainty", 0.025, 0), RANDOM, TPR, "after"),
    (("random_delay1", 0.025, 1), RANDOM, TPR, "after"),
]

def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denominator = 1 + z**2 / n
    center = p + z**2 / (2 * n)
    margin = z * sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return max(0.0, (center - margin) / denominator), min(1.0, (center + margin) / denominator)



def latest_runs(rows: pl.DataFrame, blocks: pl.DataFrame | None = None) -> pl.DataFrame:
    """Use a block row as the completion marker before selecting each seed's latest run."""
    group = [*GROUP, "seed"]
    rows = rows.with_columns(pl.col("share").round(6))
    if blocks is not None:
        blocks = blocks.with_columns(pl.col("share").round(6))
        rows = rows.join(blocks, on=[*group, "started"], how="semi")
    return rows.filter(pl.col("started") == pl.col("started").max().over(group))


def _select(frame, key):
    run, share, delay = key
    return frame.filter(pl.col("share").round(6) == round(share, 6), run=run, delay=delay)


def seed_mean(weekly: pl.DataFrame, key: Key) -> pl.DataFrame:
    """Give each seed equal weight within each calendar week."""
    return _select(weekly, key).group_by("week").agg(pl.col(*METRICS).mean()).sort("week")


def summarize(weekly: pl.DataFrame) -> pl.DataFrame:
    """Compute each seed's period average, then measure variation across seeds."""
    weekly = weekly.with_columns(pl.col("share").round(6))
    periods = []
    for period, (start, end) in PERIODS.items():
        seeds = weekly.filter(pl.col("week").is_between(start, end)).group_by(*GROUP, "seed").agg(
            pl.col(*METRICS).mean(), pl.col("labels_used").max())
        periods.append(seeds.group_by(GROUP).agg(
            pl.col(*METRICS).mean().name.suffix("_mean"),
            pl.col(*METRICS).std().name.suffix("_std"),
            pl.col("labels_used").max().alias("labels_total"), pl.len().alias("seeds")
        ).with_columns(pl.lit(period).alias("period")))
    return pl.concat(periods).sort(*GROUP, "period")


def _draw_means(diff, block, n, rng):
    if block < 1 or len(diff) == 0 or len(diff) % block:
        raise ValueError("Expected a nonempty series of whole blocks")
    means = np.asarray(diff).reshape(-1, block).mean(axis=1)
    return rng.choice(means, size=(n, len(means)), replace=True).mean(axis=1)


def block_bootstrap(diff: np.ndarray, block: int = 4, n: int = 10_000,
                    seed: int = 0) -> tuple[float, float]:
    """Take percentile bounds of means from resampled model-update blocks."""
    draws = _draw_means(diff, block, n, np.random.default_rng(seed))
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def _series(frame, metric, bounds):
    start, end = bounds
    selected = frame.filter(pl.col("week").is_between(start, end))
    if selected["week"].to_list() != list(range(start, end + 1)):
        raise ValueError(f"Expected one score per week from {start} through {end}")
    return selected[metric].to_numpy()


def _diff(means, a, b, metric, period):
    bounds = PERIODS[period]
    return _series(means[a], metric, bounds) - _series(means[b], metric, bounds)


def _comparison(diff):
    low, high = block_bootstrap(diff)
    p = wilcoxon(diff).pvalue if np.any(diff) else 1.0
    return dict(diff=float(diff.mean()), ci_low=low, ci_high=high,
                p_wilcoxon=float(p), weeks=len(diff))


def compare(weekly: pl.DataFrame, a: Key, b: Key, metric: str, period: str) -> dict:
    """Pair the seed averages by week and report the signed effect a minus b."""
    means = {key: seed_mean(weekly, key) for key in (a, b)}
    return _comparison(_diff(means, a, b, metric, period))


def holm(p: list[float]) -> list[float]:
    """Adjust from smallest p upward, preserving monotonicity and input order."""
    if np.isnan(p).any():
        raise ValueError("Holm adjustment received a NaN p-value")
    adjusted = [0.0] * len(p)
    previous = 0.0
    for rank, index in enumerate(np.argsort(p)):
        previous = min(1.0, max(previous, p[index] * (len(p) - rank)))
        adjusted[index] = previous
    return adjusted


def _means(weekly):
    keys = weekly.select(*GROUP).with_columns(pl.col("share").round(6)).unique().sort(GROUP)
    return {key: seed_mean(weekly, key) for key in keys.iter_rows()}


def _exploratory_pairs(keys):
    for key in keys:
        run, share, delay = key
        if key != FROZEN:
            yield key, FROZEN
        if run == "uncertainty":
            yield key, ("random", share, delay)
        if run.endswith("_delay1"):
            yield key, (run.removesuffix("_delay1"), share, 0)
        if run in ("shuffled_labels", "lgbm_random"):
            yield key, RANDOM


def _name(key):
    run, share, delay = key
    return f"{run}/{share:g}/{delay}"


def compare_all(weekly: pl.DataFrame) -> pl.DataFrame:
    """Adjust the available primary tests together and list each contrast once."""
    means = _means(weekly)
    primary = [item for item in PRIMARY if item[0] in means and item[1] in means]
    exploratory = [(a, b, metric, period) for a, b in _exploratory_pairs(means)
                   if b in means for metric in (TPR, "fpr") for period in ("before", "after")
                   if (a, b, metric, period) not in PRIMARY]
    rows = []
    for a, b, metric, period in primary + exploratory:
        stats = _comparison(_diff(means, a, b, metric, period))
        rows.append(dict(a=_name(a), b=_name(b), metric=metric, period=period, **stats,
                         primary=(a, b, metric, period) in PRIMARY, p_holm=None,
                         real=stats["ci_low"] > 0 or stats["ci_high"] < 0))
    for row, p in zip(rows, holm([r["p_wilcoxon"] for r in rows if r["primary"]])):
        row.update(p_holm=p, real=row["real"] and p < 0.05)
    return pl.DataFrame(rows, schema=dict(a=pl.String, b=pl.String, metric=pl.String,
                        period=pl.String, diff=pl.Float64, ci_low=pl.Float64, ci_high=pl.Float64,
                        p_wilcoxon=pl.Float64, weeks=pl.Int64, primary=pl.Boolean,
                        p_holm=pl.Float64, real=pl.Boolean))


def _check(number, passed, **detail):
    return dict(check=number, passed=passed, detail=json.dumps(detail, allow_nan=False))


def _effect_checks(means):
    order = [ALL_LABELS, ("random", 0.1, 0), RANDOM, FROZEN]
    for higher, lower in zip(order, order[1:]):
        if higher in means and lower in means:
            for metric in (TPR, "roc_auc"):
                diff = _diff(means, higher, lower, metric, "after")
                low, high = block_bootstrap(diff)
                yield _check(2, high >= 0, higher=_name(higher), lower=_name(lower),
                             metric=metric, diff=float(diff.mean()), ci_low=low, ci_high=high)
    if RANDOM in means and FROZEN in means:
        before, after = [_diff(means, RANDOM, FROZEN, TPR, p) for p in ("before", "after")]
        rng = np.random.default_rng(0)
        draws = _draw_means(after, 4, 10_000, rng) - _draw_means(before, 4, 10_000, rng)
        low, high = np.percentile(draws, [2.5, 97.5])
        yield _check(3, bool(low > 0 and after.mean() > before.mean()), before=before.mean(),
                     after=after.mean(), diff=after.mean()-before.mean(), ci_low=low, ci_high=high)
    shuffled = ("shuffled_labels", 0.025, 0)
    if RANDOM in means and shuffled in means:
        gain = _diff(means, RANDOM, shuffled, TPR, "after").mean()
        yield _check(4, bool(gain > 0), metric=TPR, random_minus_shuffled=gain)


def _calibration(weekly, key):
    """Each seed-week has its own deployed threshold and Wilson interval."""
    rows = _select(weekly, key)
    if {"fpr_low", "fpr_high"} <= set(rows.columns):
        hits = rows.select(pl.lit(0.01).is_between("fpr_low", "fpr_high").mean()).item()
    else:
        # The study has 2,500 clean files per week; the stream logs exact bounds.
        bounds = [wilson_interval(round(fpr * 2500), 2500) for fpr in rows["fpr"]]
        hits = np.mean([low <= 0.01 <= high for low, high in bounds])
    return _check(5, None, run=key[0], share=key[1], delay=key[2], coverage=hits,
                  fpr_std=rows["fpr"].std(), noise_floor=0.0045)


def _reference_checks(means, results, file_type):
    if FROZEN not in means:
        return
    path = results / "weekly" / file_type / "horizon_recent_zerodrift.csv"
    recent = _series(pl.read_csv(path).sort("week"), TPR, (53, 64)).mean()
    frozen = _series(means[FROZEN], TPR, (53, 64)).mean()
    for key in (FROZEN, RANDOM, ALL_LABELS):
        if key in means:
            score = _series(means[key], TPR, (53, 64)).mean()
            fraction = None if np.isclose(recent-frozen, 0, rtol=0, atol=1e-15) else (
                (score - frozen) / (recent - frozen))
            yield _check(6, None, run=key[0], mean=score, recent=recent, frozen=frozen,
                         gap_closed=fraction)


def run_checks(weekly: pl.DataFrame, results: Path) -> pl.DataFrame:
    """Check the expected effects and report calibration and outside-reference context."""
    means = _means(weekly)
    rows = list(_effect_checks(means))
    rows.extend(_calibration(weekly, key) for key in means if key != FROZEN)
    if FROZEN in means:
        if "file_type" in weekly.columns:
            file_type = weekly["file_type"].unique().item()
        else:
            from utils.config import load_config
            file_type = load_config(seed=False)["data"]["file_type"]
        rows.extend(_reference_checks(means, results, file_type))
    return pl.DataFrame(rows, schema=dict(check=pl.Int64, passed=pl.Boolean, detail=pl.String))


def _validate_metrics(weekly):
    """Report the first incomplete observation before computing any statistics."""
    invalid = [pl.col(m).is_null() | pl.col(m).is_nan() for m in METRICS]
    first = weekly.filter(pl.any_horizontal(invalid)).head(1)
    if first.height:
        row = first.row(0, named=True)
        metric = next(m for m in METRICS if row[m] is None or np.isnan(row[m]))
        context = ", ".join(f"{key}={row[key]}" for key in ("run", "share", "seed", "week"))
        raise ValueError(f"Missing or NaN metric {metric}: {context}")


def main():
    """Rebuild all three tables from the latest completed inputs."""
    results = Path("results")
    weekly = pl.read_csv(results / "continual_weekly.csv",
                         schema_overrides={metric: pl.Float64 for metric in METRICS})
    blocks = results / "continual.csv"
    weekly = latest_runs(weekly, pl.read_csv(blocks) if blocks.exists() else weekly.clear())
    _validate_metrics(weekly)
    comparisons = compare_all(weekly)
    checks = run_checks(weekly, results)
    summarize(weekly).write_csv(results / "continual_summary.csv")
    comparisons.write_csv(results / "continual_compare.csv")
    checks.write_csv(results / "continual_checks.csv")
    present = comparisons.filter(primary=True)
    names = set(present.select("a", "b", "metric", "period").iter_rows())
    for a, b, metric, period in PRIMARY:
        if (_name(a), _name(b), metric, period) not in names:
            print("Missing primary comparison:", _name(a), "vs", _name(b), metric, period)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, fmt_str_lengths=300):
        print(present)
        print(checks)


if __name__ == "__main__":
    main()
