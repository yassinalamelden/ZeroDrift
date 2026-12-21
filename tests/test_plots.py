from shutil import copy2, copytree

import polars as pl
import pytest

from eval import plots
from eval.plots import draw_all, latest
from utils.config import REPO_ROOT, load_config


EXISTING = {"workflow", "model_architecture", "time_split", "training_curves_dotnet",
            "tuning_loss_dotnet", "main_results", "weekly_results", "drift_year",
            "embedding_map", "challenge_threshold", "challenge_groups", "data_overview"}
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


def test_incomplete_rerun_uses_older_weekly_scores(tmp_path):
    weekly = pl.DataFrame({"run": ["random"] * 3, "share": [.025] * 3, "delay": [0] * 3,
                           "seed": [42] * 3, "started": ["run1", "run1", "run2"],
                           "week": [30, 31, 30], "fpr": [.01, .02, .99]})
    weekly.write_csv(tmp_path / "continual_weekly.csv")
    weekly.head(1).select("run", "share", "delay", "seed", "started").write_csv(tmp_path / "continual.csv")
    selected = plots._continual_weekly(tmp_path).sort("week")
    assert selected.select("started", "week", "fpr").rows() == [("run1", 30, .01), ("run1", 31, .02)]


def test_other_file_type_rows_are_not_plotted(tmp_path):
    weekly = pl.DataFrame({"run": ["random"] * 2, "share": [.025] * 2, "delay": [0] * 2,
                           "seed": [42] * 2, "started": ["run1", "run2"], "week": [30, 30],
                           "file_type": ["Dot_Net", "Win64"], "fpr": [.01, .99]})
    weekly.write_csv(tmp_path / "continual_weekly.csv")
    weekly.select("run", "share", "delay", "seed", "started", "file_type").write_csv(tmp_path / "continual.csv")
    assert plots._continual_weekly(tmp_path)["fpr"].to_list() == [.01]


@pytest.fixture
def study_results(tmp_path):
    weekly, summary = [], []
    for run, share in (("frozen", 0.), ("threshold_only", 0.), ("random", .025), ("random", .05),
                       ("uncertainty", .025), ("all_labels", .975), ("lgbm_random", .025)):
        for week in (30, 31, 32):
            weekly.append(dict(run=run, share=share, delay=0, seed=42, started="run1", week=week,
                               tpr_at_1fpr=.9, tpr_at_01fpr=.8, roc_auc=.95, f1=.91,
                               fpr=.012, fpr_low=.008, fpr_high=.017))
        summary.append(dict(run=run, share=share, delay=0, period="after", seeds=2 if share == .05 else 3,
                            tpr_at_1fpr_mean=.9, tpr_at_1fpr_std=.02, fpr_mean=.012, fpr_std=.001))
    frame = pl.DataFrame(weekly)
    frame.write_csv(tmp_path / "continual_weekly.csv")
    frame.select("run", "share", "delay", "seed", "started").unique().write_csv(tmp_path / "continual.csv")
    pl.DataFrame(summary).write_csv(tmp_path / "continual_summary.csv")
    return tmp_path


def test_continual_figures_require_completion_marker(study_results):
    (study_results / "continual.csv").unlink()
    for build in (plots.continual_lines, plots.label_budget, plots.calibration):
        assert build(study_results) is None


def test_budget_identifies_point_with_fewer_seeds(study_results):
    fig = plots.label_budget(study_results)
    labels = fig.axes[0].get_legend_handles_labels()[1]
    assert "Random (5%: 3 seeds, 7.5%: 2 seeds)" in labels
    assert "Uncertainty (3 seeds)" in labels
    plots.plt.close(fig)


def test_new_figures_from_small_results(study_results):
    tmp_path = study_results
    saved = REPO_ROOT / "results"
    for name in ("zerodrift.csv", "baselines.csv"):
        copy2(saved / name, tmp_path / name)
    for name in ("weekly", "history", "data_report", "embedding_map", "error_analysis"):
        copytree(saved / name, tmp_path / name)

    cause = tmp_path / "drift_cause"
    cause.mkdir()
    pl.DataFrame({"group": ["general", "strings"], "psi_clean": [.1, .2]}).write_csv(cause / "group_shift.csv")
    pl.DataFrame({"group": ["strings", "general"], "fraction_removed": [-.2, .4]}).write_csv(cause / "intervention_groups.csv")

    paths = draw_all(load_config(), tmp_path, tmp_path / "figures")
    assert {p.stem for p in paths} == EXISTING | NEW
    assert all(p.read_bytes().startswith(b"\x89PNG") and p.stat().st_size > 10_000 for p in paths)
