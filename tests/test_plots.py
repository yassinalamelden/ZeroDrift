from shutil import copy2, copytree

import polars as pl

from eval import plots
from eval.plots import draw_all, latest
from utils.config import REPO_ROOT, load_config


EXISTING = {"workflow", "model_architecture", "time_split", "training_curves_dotnet",
            "tuning_loss_dotnet", "main_results", "weekly_results", "drift_year"}
NEW = {"continual", "label_budget", "calibration", "drift_cause"}


def test_every_figure_is_built_from_the_saved_results(tmp_path):
    paths = draw_all(load_config(), REPO_ROOT / "results", tmp_path)
    assert EXISTING <= {p.stem for p in paths}
    assert all(p.read_bytes().startswith(b"\x89PNG") and p.stat().st_size > 10_000 for p in paths)


def test_latest_row_wins(tmp_path):
    path = tmp_path / "x.csv"
    pl.DataFrame({"run": ["a", "a", "b"], "file_type": ["Win64"] * 3, "v": [1, 2, 3]}).write_csv(path)
    assert latest(path, "a", "Win64")["v"] == 2


def test_new_figures_need_their_results(tmp_path):
    for build in (plots.continual_lines, plots.label_budget, plots.calibration, plots.drift_cause_bars):
        assert build(tmp_path) is None


def test_new_figures_from_small_results(tmp_path):
    saved = REPO_ROOT / "results"
    for name in ("zerodrift.csv", "baselines.csv"):
        copy2(saved / name, tmp_path / name)
    for name in ("weekly", "history"):
        copytree(saved / name, tmp_path / name)

    weekly, summary = [], []
    for run, share in (("frozen", 0.), ("threshold_only", 0.), ("random", .025),
                       ("uncertainty", .025), ("all_labels", .975), ("lgbm_random", .025)):
        for week in (30, 31, 32):
            weekly.append(dict(run=run, share=share, delay=0, seed=42, started="run1", week=week,
                               tpr_at_1fpr=.9, tpr_at_01fpr=.8, roc_auc=.95, f1=.91,
                               fpr=.012, fpr_low=.008, fpr_high=.017))
        summary.append(dict(run=run, share=share, delay=0, period="after",
                            tpr_at_1fpr_mean=.9, tpr_at_1fpr_std=.02, fpr_mean=.012, fpr_std=.001))
    pl.DataFrame(weekly).write_csv(tmp_path / "continual_weekly.csv")
    pl.DataFrame(summary).write_csv(tmp_path / "continual_summary.csv")
    cause = tmp_path / "drift_cause"
    cause.mkdir()
    pl.DataFrame({"group": ["general", "strings"], "psi_clean": [.1, .2]}).write_csv(cause / "group_shift.csv")
    pl.DataFrame({"group": ["strings", "general"], "fraction_removed": [-.2, .4]}).write_csv(cause / "intervention_groups.csv")

    paths = draw_all(load_config(), tmp_path, tmp_path / "figures")
    assert {p.stem for p in paths} == EXISTING | NEW
    assert all(p.read_bytes().startswith(b"\x89PNG") and p.stat().st_size > 10_000 for p in paths)
