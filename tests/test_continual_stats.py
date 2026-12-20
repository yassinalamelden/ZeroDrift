import json

import numpy as np
import polars as pl
import pytest

from eval.continual_stats import (
    METRICS, block_bootstrap, compare, compare_all, holm, latest_runs, main,
    run_checks, summarize,
)

FROZEN = ("frozen", 0.0, 0)
RANDOM = ("random", 0.025, 0)
KEYS = [FROZEN, RANDOM, ("random", 0.10, 0), ("all_labels", 0.975, 0),
        ("uncertainty", 0.025, 0), ("random_delay1", 0.025, 1),
        ("uncertainty_delay1", 0.025, 1), ("threshold_only", 0.0, 0),
        ("shuffled_labels", 0.025, 0), ("lgbm_random", 0.025, 0)]


@pytest.fixture
def weekly():
    rows = []
    for run, share, delay in KEYS:
        for seed in (42, 43):
            for week in range(17, 65):
                value = 0.8 if seed == 42 else 0.9
                rows.append(dict(run=run, share=share, delay=delay, seed=seed, week=week,
                                 started="2026-12-01", file_type="Dot_Net", labels_used=week,
                                 **{metric: value for metric in METRICS}))
    return pl.DataFrame(rows).with_columns(pl.lit(0.01).alias("fpr"))


def test_latest_runs_drops_older_reruns(weekly):
    old = weekly.head(2)
    new = old.with_columns(pl.lit("2026-12-02").alias("started"))
    assert latest_runs(pl.concat([new, old])).equals(new)


def test_latest_runs_ignores_newer_unfinished_run(weekly):
    old = weekly.filter(pl.col("run") == "random").head(2)
    new = old.with_columns(pl.lit("2026-12-02").alias("started"))
    blocks = old.head(1).with_columns((pl.col("share") + 1e-12))
    assert latest_runs(pl.concat([new, old]), blocks).equals(old)


def test_summarize_means_and_stds_over_seeds(weekly):
    row = summarize(weekly).filter(run="frozen", period="after").row(0, named=True)
    assert row["f1_mean"] == pytest.approx(0.85)
    assert row["f1_std"] == pytest.approx(0.07071068)
    assert (row["labels_total"], row["seeds"]) == (64, 2)


def test_block_bootstrap_contains_true_mean_and_needs_whole_blocks():
    lo, hi = block_bootstrap(np.full(32, 0.1))
    assert lo == hi == pytest.approx(0.1)
    with pytest.raises(ValueError):
        block_bootstrap(np.ones(30))


def change_gain(frame, gain):
    selected = (pl.col("run") == "random") & (pl.col("share") == 0.025) & (pl.col("week") >= 33)
    return frame.with_columns((pl.col("tpr_at_1fpr") + pl.when(selected).then(gain)
                               .otherwise(0)).alias("tpr_at_1fpr"))


def test_compare_detects_a_real_gain(weekly):
    data = change_gain(weekly, 0.05 + 0.001 * (((pl.col("week") - 33) // 4) % 2))
    result = compare(data, RANDOM, FROZEN, "tpr_at_1fpr", "after")
    assert result["weeks"] == 32
    assert result["diff"] == pytest.approx(0.0505)
    assert 0 < result["ci_low"] < result["ci_high"]


def test_compare_identical_runs(weekly):
    result = compare(weekly, RANDOM, FROZEN, "f1", "before")
    assert result == dict(diff=0, ci_low=0, ci_high=0, p_wilcoxon=1, p_block=1, weeks=8)


def test_float_noise_is_not_an_effect(weekly):
    noisy = weekly.with_columns(pl.when((pl.col("run") == "random") & (pl.col("week") % 2 == 0))
                                .then(pl.col("tpr_at_1fpr") + 1e-17).otherwise(pl.col("tpr_at_1fpr"))
                                .alias("tpr_at_1fpr"))
    result = compare(noisy, RANDOM, FROZEN, "tpr_at_1fpr", "after")
    assert result["p_wilcoxon"] == result["p_block"] == 1.0
    row = compare_all(noisy).filter(a="random/0.025/0", b="frozen/0/0", metric="tpr_at_1fpr",
                                    period="after")
    assert not row["real"].item() and row["p_holm"].item() == 1.0


def test_before_period_is_never_real(weekly):
    data = weekly.with_columns(pl.when((pl.col("run") == "random") & (pl.col("week") < 25))
                               .then(pl.col("tpr_at_1fpr") + 0.1).otherwise(pl.col("tpr_at_1fpr"))
                               .alias("tpr_at_1fpr"))
    rows = compare_all(data).filter(metric="tpr_at_1fpr", period="before",
                                    a="random/0.025/0", b="frozen/0/0")
    assert rows["ci_low"].item() > 0.09 and not rows["real"].item()


def test_block_p_uses_four_week_means():
    from eval.continual_stats import _comparison
    diff = np.repeat([1.0, 2, 3, 4, 5, 6, 7, 8], 4) + np.tile([-.1, .1, -.1, .1], 8)
    result = _comparison(diff)
    assert result["p_block"] == pytest.approx(2 / 256)  # eight positive block means
    assert result["p_wilcoxon"] < result["p_block"]  # 32 weeks look more significant


def test_holm_uses_block_p(weekly):
    data = change_gain(weekly, 0.05 + 0.001 * (((pl.col("week") - 33) // 4) % 2))
    rows = compare_all(data).filter(primary=True)
    first = rows.row(0, named=True)
    assert first["p_holm"] == pytest.approx(min(1, first["p_block"] * 4))
    assert first["p_holm"] > first["p_wilcoxon"] * 4


def test_updating_arms_are_compared_with_threshold_only(weekly):
    rows = compare_all(weekly).filter(b="threshold_only/0/0", period="after")
    assert set(rows["metric"]) == {"tpr_at_1fpr", "fpr"}
    assert {"random/0.025/0", "random_delay1/0.025/1", "shuffled_labels/0.025/0",
            "lgbm_random/0.025/0", "all_labels/0.975/0"} <= set(rows["a"])
    assert "frozen/0/0" not in set(rows["a"])


def test_other_file_type_rerun_does_not_replace_rows(weekly):
    win = weekly.filter(run="random", seed=42).with_columns(
        pl.lit("Win64").alias("file_type"), pl.lit("2026-12-09").alias("started"))
    both = latest_runs(pl.concat([weekly, win]))
    assert both.filter(file_type="Dot_Net").height == weekly.height
    assert latest_runs(pl.concat([weekly, win]), file_type="Dot_Net").height == weekly.height


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03, 0.2]) == pytest.approx([0.04, 0.09, 0.09, 0.2])


def test_compare_all_has_four_primary_rows(weekly):
    rows = compare_all(weekly)
    assert rows["primary"].sum() == 4
    assert (rows["p_holm"].is_not_null() == rows["primary"]).all()
    assert not rows["real"].any()
    assert rows.height == 4 * (len(KEYS) - 1 + 5 + 8)


def reference(results):
    folder = results / "weekly" / "Dot_Net"
    folder.mkdir(parents=True)
    pl.DataFrame({"week": range(53, 65), "tpr_at_1fpr": [0.95] * 12}).write_csv(
        folder / "horizon_recent_zerodrift.csv")


def test_checks_flag_an_order_break_only_when_significant(weekly, tmp_path):
    reference(tmp_path)
    for gain, expected in [(pl.when(pl.col("week") % 8 < 4).then(-0.02).otherwise(0.018), True),
                           (-0.1, False)]:
        checks = run_checks(change_gain(weekly, gain), tmp_path)
        assert checks.filter(check=2)["passed"].all() == expected


def test_check_6_reports_the_share_of_the_gap_closed(weekly, tmp_path):
    reference(tmp_path)
    checks = run_checks(change_gain(weekly, 0.05), tmp_path)
    details = [json.loads(d) for d in checks.filter(check=6)["detail"]]
    random = next(row for row in details if row["run"] == "random")
    assert random["gap_closed"] == pytest.approx(0.5)
    assert checks.filter(check=3)["passed"].to_list() == [True]
    assert checks.filter(check=4)["passed"].to_list() == [True]
    assert checks.filter(check=5)["passed"].is_null().all()
    calibration = json.loads(checks.filter(check=5)["detail"][0])
    assert calibration["coverage"] == 1
    assert calibration["noise_floor"] == 0.0045


def test_cli_partial_stream(weekly, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    reference(results)
    partial = weekly.filter(pl.col("run") == "frozen")
    partial.write_csv(results / "continual_weekly.csv")
    partial.drop("week").unique().write_csv(results / "continual.csv")
    main()
    assert "missing" in capsys.readouterr().out.lower()
    assert pl.read_csv(results / "continual_compare.csv").is_empty()
    assert pl.read_csv(results / "continual_summary.csv").height == 3
    assert pl.read_csv(results / "continual_checks.csv").height >= 1


def test_calibration_uses_observed_wilson_limits(weekly, tmp_path):
    random = weekly.filter(run="random", share=0.025).with_columns(
        pl.when(pl.col("week") % 2 == 0).then(0.02).otherwise(0.0).alias("fpr_low"),
        pl.lit(0.03).alias("fpr_high"),
        pl.when(pl.col("week") % 2 == 0).then(0.025).otherwise(0.005).alias("fpr"),
    )
    checks = run_checks(random, tmp_path)
    calibration = json.loads(checks.filter(check=5)["detail"].item())
    assert calibration["coverage"] == 0.5
    assert calibration["fpr_std"] == pytest.approx(0.01 * np.sqrt(32 / 31))


def test_cli_replaces_partial_results_with_completed_runs(weekly, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    reference(results)
    generated = change_gain(weekly, 0.05)
    generated.write_csv(results / "continual_weekly.csv")
    markers = generated.select("run", "seed", "share", "delay", "started").unique()
    markers.filter(run="frozen").write_csv(results / "continual.csv")
    main()
    assert "Missing primary comparison" in capsys.readouterr().out
    markers.write_csv(results / "continual.csv")
    main()
    assert "Missing primary comparison" not in capsys.readouterr().out
    comparison = pl.read_csv(results / "continual_compare.csv")
    assert comparison.filter(primary=True).height == 4
    assert comparison.filter(a="random/0.025/0", b="frozen/0/0", metric="tpr_at_1fpr",
                             period="after")["real"].item()
    assert pl.read_csv(results / "continual_summary.csv").height == len(KEYS) * 3


def test_bootstrap_resamples_update_blocks():
    series = np.tile([1, 1, 1, 1, 0, 0, 0, 0], 4)
    assert block_bootstrap(series) == pytest.approx((0.125, 0.875))


def test_holm_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        holm([0.2, float("nan"), 0.01])


@pytest.mark.parametrize("invalid", [None, float("nan")], ids=["null", "nan"])
def test_main_identifies_invalid_metric(weekly, tmp_path, monkeypatch, invalid):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    results.mkdir()
    rows = weekly.filter(run="random", share=0.025, seed=42).with_columns(
        pl.when(pl.col("week") == 35).then(invalid).otherwise(pl.col("roc_auc")).alias("roc_auc")
    )
    rows.write_csv(results / "continual_weekly.csv")
    rows.drop("week").head(1).write_csv(results / "continual.csv")
    with pytest.raises(ValueError, match=r"roc_auc.*run=random.*share=0\.025.*seed=42.*week=35"):
        main()
