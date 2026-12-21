"""WP5: draw every figure of the report from the saved CSVs.

    python -m eval.plots     # writes report/figures/*.png

No number is typed by hand here: results come from results/, diagrams from the config.
"""
from math import floor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MultipleLocator, PercentFormatter

from eval.continual_stats import latest_runs, seed_mean
from utils.config import REPO_ROOT, load_config

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = {"zerodrift": ("ZeroDrift", BLUE), "lgbm": ("LightGBM", ORANGE)}  # a model keeps its color in every figure
TYPES = {"Dot_Net": ".NET", "Win64": "Win64"}
TUNING_RUNS = {
    "base": "Learning rate 0.001", "lr3": "Learning rate 0.0003 (chosen)", "lr1": "Learning rate 0.0001",
    "drop50": "0.001, dropout 0.5", "lr3_drop50": "0.0003, dropout 0.5", "lr3_wide50": "0.0003, dropout 0.5, wider",
}
STYLE = {
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True, "axes.titlelocation": "left",
    "axes.titleweight": "semibold", "xtick.major.size": 0, "ytick.major.size": 0, "lines.linewidth": 2, "legend.frameon": False,
}


def latest(path: Path, run: str, file_type: str) -> dict:
    """The newest row of one run in a summary CSV."""
    return pl.read_csv(path).filter((pl.col("run") == run) & (pl.col("file_type") == file_type)).row(-1, named=True)


def main_results(results: Path) -> plt.Figure:
    """Bars: the three main test metrics for both models and file types."""
    metrics = {"test_tpr_at_1fpr": "TPR at\n1% FPR", "test_tpr_at_01fpr": "TPR at\n0.1% FPR", "challenge_detection": "Challenge\nmalware"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (file_type, title) in zip(axes, TYPES.items()):
        for i, (run, (name, color)) in enumerate(MODELS.items()):
            row = latest(results / ("zerodrift.csv" if run == "zerodrift" else "baselines.csv"), run, file_type)
            bars = ax.bar([x + (i - 0.5) * 0.36 for x in range(len(metrics))], [row[m] for m in metrics], 0.33, color=color, label=name)
            ax.bar_label(bars, labels=[f"{100 * row[m]:.1f}%" for m in metrics], padding=2, fontsize=9)
        ax.set(title=title, xticks=range(len(metrics)), xticklabels=metrics.values(), ylim=(0, 1.1), yticks=[0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def weekly_results(results: Path) -> plt.Figure:
    """Lines: TPR at 1% FPR in each of the 12 test weeks."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, (file_type, title) in zip(axes, TYPES.items()):
        for run, (name, color) in MODELS.items():
            w = pl.read_csv(results / "weekly" / file_type / f"{run}.csv")
            ax.plot(w["week"], w["tpr_at_1fpr"], color=color, label=name, marker="o", ms=5)
        ax.set(title=title, xlabel="Test week", xticks=range(53, 65), ylim=(0.8, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("TPR at 1% FPR (axis starts at 80%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def drift_year(results: Path) -> plt.Figure:
    """Lines: how models trained on weeks 1-12 age, next to models trained on weeks 37-48."""
    panels = {"tpr_at_1fpr": "Malware caught at 1% FPR", "fpr": "Clean files flagged at the validation threshold"}
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True)
    for ax, (metric, title) in zip(axes, panels.items()):
        for window, style in (("old", "-"), ("recent", (0, (1, 1.2)))):
            for run, (name, color) in MODELS.items():
                w = pl.read_csv(results / "weekly" / "Dot_Net" / f"horizon_{window}_{run}.csv")
                weeks = "1-12" if window == "old" else "37-48"
                ax.plot(w["week"], w[metric], color=color, ls=style, label=f"{name}, trained on weeks {weeks}")
        ax.set(title=title, xlim=(16.5, 64.5), xticks=range(17, 65, 4))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylim(0.4, 1.02)
    axes[0].set_ylabel("Axis starts at 40%")
    axes[1].set_ylim(0, 0.12)
    axes[1].axhline(0.01, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    axes[1].text(39, 0.0115, "Target 1%", color=MUTED, va="bottom", fontsize=9)
    axes[1].set_xlabel("Test week")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


CONTINUAL_ARMS = {
    "threshold_only": (0.0, "Threshold only", AQUA, "--"),
    "random": (0.025, "Random 2.5%", BLUE, "-"),
    "uncertainty": (0.025, "Uncertainty 2.5%", VIOLET, "--"),
    "all_labels": (0.975, "All labels", INK, ":"),
    "lgbm_random": (0.025, "LightGBM random 2.5%", ORANGE, "-."),
    "frozen": (0.0, "Frozen", MUTED, "-"),
}


def _continual_weekly(results: Path) -> pl.DataFrame | None:
    path = results / "continual_weekly.csv"
    blocks = results / "continual.csv"
    if not path.exists() or not blocks.exists():
        return None
    file_type = load_config(seed=False)["data"]["file_type"]
    return latest_runs(pl.read_csv(path), pl.read_csv(blocks), file_type)


def _week_axis(ax):
    ax.set(xlim=(16.5, 64.5), xticks=[17, 21, 25, 31, 37, 41, 45, 49, 53, 57, 61, 64])
    ax.axvline(31, color=MUTED, ls=":", lw=1.2, label="Shock (week 31)")
    ax.yaxis.set_major_formatter(PercentFormatter(1))


def continual_lines(results: Path) -> plt.Figure | None:
    """Weekly seed means for the six immediate-update comparison arms."""
    weekly = _continual_weekly(results)
    if weekly is None:
        return None
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    for run, (share, label, color, style) in CONTINUAL_ARMS.items():
        scores = seed_mean(weekly, (run, share, 0))
        for ax, metric in ((a, "tpr_at_1fpr"), (b, "fpr")):
            ax.plot(scores["week"], scores[metric], color=color, ls=style, label=label,
                    lw=2.5 if ax is a and run == "frozen" else 1.6)
    for ax in (a, b):
        _week_axis(ax)
    b.axhline(.01, color=MUTED, ls="--", lw=1.2, label="1% target")
    a.set_title("Malware caught at 1% FPR", pad=19)
    a.text(0, 1.015, "Threshold only = Frozen here (this metric ignores the threshold)",
           transform=a.transAxes, fontsize=9, color=MUTED)
    _label_tpr_axis(a, "True positive rate")
    b.set(title="Clean files flagged at the run's threshold", ylabel="False positive rate", xlabel="Test week", ylim=(0, None))
    fig.legend(*b.get_legend_handles_labels(), loc="upper center", ncols=4, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .91))
    return fig


def _label_tpr_axis(ax, label):
    # Round the lower limit down to a whole five percentage points so the label is exact.
    bottom = max(0, floor(ax.get_ylim()[0] * 20) / 20)
    ax.set_ylim(bottom=bottom)
    ax.set_ylabel(f"{label}\n(Axis starts at {bottom:.0%})")


def _budget_label(run, budget, seeds):
    def count(n):
        return f"{n} seed" if n == 1 else f"{n} seeds"

    if seeds.n_unique() == 1:
        return f"{run.capitalize()} ({count(seeds[0])})"
    counts = ", ".join(f"{x * 100:g}%: {count(n)}" for x, n in zip(budget, seeds))
    return f"{run.capitalize()} ({counts})"


def label_budget(results: Path) -> plt.Figure | None:
    """After-period means and between-seed standard deviations by total label share."""
    path = results / "continual_summary.csv"
    if not path.exists() or not (results / "continual.csv").exists():
        return None
    after = pl.read_csv(path).filter(period="after", delay=0).sort("share")
    calibration_share = load_config()["continual"]["calibration_share"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
    for ax, metric, title in zip(axes, ("tpr_at_1fpr", "fpr"), ("Malware caught at 1% FPR", "Clean files flagged")):
        for run, color, marker in (("random", BLUE, "o"), ("uncertainty", VIOLET, "s")):
            rows = after.filter(run=run)
            if rows.is_empty():
                continue
            budget = calibration_share + rows["share"].round(6)
            ax.errorbar(budget, rows[f"{metric}_mean"], yerr=rows[f"{metric}_std"].to_numpy(),
                        color=color, marker=marker, capsize=3, label=_budget_label(run, budget, rows["seeds"]))
        for run in ("frozen", "all_labels"):
            share, label, color, _ = CONTINUAL_ARMS[run]
            ref = after.filter(pl.col("share").round(6) == share, run=run)
            if ref.height:
                ax.axhline(ref[f"{metric}_mean"].item(), color=color, ls="--" if run == "frozen" else ":", label=label)
        ax.set(title=title, xlabel="Labels per block (calibration + training)", ylabel="Weeks 33–64 mean")
        ax.set_xticks(sorted(set(calibration_share + after.filter(run="random")["share"].round(6))))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    _label_tpr_axis(axes[0], "Weeks 33–64 mean")
    axes[1].set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=2, fontsize=9,
               title="Points show mean ± standard deviation across seeds")
    fig.tight_layout(rect=(0, 0, 1, .80))
    return fig


def calibration(results: Path) -> plt.Figure | None:
    """Realized weekly FPR and Wilson intervals for two matched runs of the first seed."""
    weekly = _continual_weekly(results)
    if weekly is None:
        return None
    seed = load_config(seed=False)["continual"]["seeds"][0]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axhspan(.01 - .0045, .01 + .0045, color=MUTED, alpha=.15, label="Noise floor (±0.45 pp)")
    for run in ("threshold_only", "random"):
        share, label, color, style = CONTINUAL_ARMS[run]
        w = weekly.filter(pl.col("share").round(6) == share, run=run, delay=0, seed=seed).sort("week")
        ax.fill_between(w["week"], w["fpr_low"], w["fpr_high"], color=color, alpha=.18)
        ax.plot(w["week"], w["fpr"], color=color, ls=style, label=label)
    ax.axhline(.01, color=INK, ls="--", lw=1.2, label="1% target")
    _week_axis(ax)
    ax.set(title=f"Weekly false positive rates with Wilson intervals (seed {seed})", ylabel="False positive rate", xlabel="Test week",
           ylim=(0, None))
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncols=5, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .91))
    return fig


def drift_cause_bars(results: Path) -> plt.Figure | None:
    """Align group shifts and signed stage A intervention effects by feature group."""
    folder = results / "drift_cause"
    shift, intervention = folder / "group_shift.csv", folder / "intervention_groups.csv"
    if not shift.exists() or not intervention.exists():
        return None
    rows = pl.read_csv(shift).join(pl.read_csv(intervention), on="group", how="full", coalesce=True).sort("psi_clean", nulls_last=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.8), sharey=True)
    a.barh(rows["group"], rows["psi_clean"], color=BLUE)
    b.barh(rows["group"], rows["fraction_removed"], color=ORANGE)
    a.set(title="Clean-file distribution shift", xlabel="Population stability index (PSI)", ylabel="Feature group")
    b.set(title="Neutralizing each group", xlabel="Share of the week-31 FPR jump removed")
    b.text(.5, -.18, "Below zero, neutralizing made false alarms worse.\nBars need not sum to 100%.",
           transform=b.transAxes, ha="center", va="top", fontsize=9, color=MUTED)
    b.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.axvline(0, color=MUTED, lw=1)
    for ax in (a, b):
        ax.grid(False)
        ax.grid(axis="x")
    fig.tight_layout(w_pad=2)
    return fig


def training_curves(results: Path) -> plt.Figure:
    """Loss and validation TPR over 30 epochs, with the settings of the final .NET model."""
    h = pl.read_csv(results / "history" / "Dot_Net" / "lr3.csv")
    average = (h["val_tpr_at_1fpr"] + h["val_tpr_at_01fpr"]) / 2
    best = h["epoch"][average.arg_max()]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
    a.plot(h["epoch"], h["train_loss"], color=AQUA, label="Training")
    a.plot(h["epoch"], h["val_loss"], color=VIOLET, label="Validation")
    a.set(title="Loss", ylim=(0, 0.15))
    b.plot(h["epoch"], h["val_tpr_at_1fpr"], color=VIOLET, label="At 1% FPR")
    b.plot(h["epoch"], h["val_tpr_at_01fpr"], color=AQUA, label="At 0.1% FPR")
    b.set(title="Validation malware caught", ylim=(0, 1.05))
    b.yaxis.set_major_formatter(PercentFormatter(1))
    for ax, y in ((a, 0.004), (b, 0.03)):
        ax.axvline(best, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
        ax.text(best + 0.5, y, f"Epoch {best}: model we keep", color=MUTED, fontsize=9)
        ax.set(xlabel="Epoch", xlim=(1, 30), xticks=[1, 5, 10, 15, 20, 25, 30])
    a.legend(loc="upper center", ncols=2)
    b.legend(loc="lower center", bbox_to_anchor=(0.5, 0.12), ncols=2)
    fig.tight_layout(w_pad=3)
    return fig


def tuning_loss(results: Path) -> plt.Figure:
    """Training and validation loss of the six tuning runs."""
    fig, axes = plt.subplots(2, 3, figsize=(9, 5), sharex=True, sharey=True)
    for ax, (run, title) in zip(axes.flat, TUNING_RUNS.items()):
        h = pl.read_csv(results / "history" / "Dot_Net" / f"{run}.csv")
        ax.plot(h["epoch"], h["train_loss"], color=AQUA, label="Training loss")
        ax.plot(h["epoch"], h["val_loss"], color=VIOLET, label="Validation loss")
        low = h["val_loss"].arg_min()
        ax.plot(h["epoch"][low], h["val_loss"][low], "o", ms=8, color=VIOLET, mec="white", mew=2, zorder=5)
        ax.set(xlim=(1, 30), ylim=(0, 0.16), xticks=[1, 10, 20, 30])
        ax.set_title(title, fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncols=2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def data_overview(results: Path) -> plt.Figure:
    """For each file type with a data report: class balance and family labels per week, and the most common families."""
    types = [t for t in TYPES if (results / "data_report" / t / "weekly.csv").exists()]
    fig, axes = plt.subplots(len(types), 2, figsize=(9, 3.1 * len(types)), squeeze=False)
    spans = {"train": BLUE, "val": AQUA, "test": ORANGE}
    for (a, b), file_type in zip(axes, types):
        w = pl.read_csv(results / "data_report" / file_type / "weekly.csv")
        families = pl.read_csv(results / "data_report" / file_type / "families.csv")
        for split, color in spans.items():
            weeks = w.filter(pl.col("split") == split)["week"]
            if len(weeks):
                a.axvspan(weeks.min() - 0.5, weeks.max() + 0.5, color=color, alpha=0.08, lw=0)
        a.plot(w["week"], w["family_share"], color=INK)
        a.set(title=f"{TYPES[file_type]}: malware with a family label", ylim=(0, 1), xlim=(0.5, w["week"].max() + 0.5),
              xticks=[1, 17, 33, 49, 64])
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        balance = w.filter(pl.col("split") != "test")
        low, high = balance.select(pl.min_horizontal(pl.col("benign").min(), pl.col("malicious").min())).item(), \
            balance.select(pl.max_horizontal(pl.col("benign").max(), pl.col("malicious").max())).item()
        each = f"{low:,}" if low == high else f"{low:,}-{high:,}"
        a.text(1.5, 0.05, f"Weeks {balance['week'].min()}-{balance['week'].max()}: {each} clean + {each} malware a week",
               color=MUTED, fontsize=8.5)

        totals = {s: max(1, int(families[s].sum())) for s in ("train", "test")}  # all malware, with or without a family
        top = families.filter(pl.col("family") != "(no family label)").head(8)
        ys = range(len(top))
        b.barh([y - 0.19 for y in ys], top["train"] / totals["train"], 0.36, color=BLUE, label="Training weeks")
        b.barh([y + 0.19 for y in ys], top["test"] / totals["test"], 0.36, color=ORANGE, label="Test weeks")
        b.set(title="Most common families", xlabel="Share of all malware", yticks=list(ys))
        b.set_yticklabels(top["family"], fontsize=9)
        b.tick_params(axis="y", colors=INK)
        b.invert_yaxis()
        b.grid(axis="x")
        b.grid(axis="y", visible=False)
        largest = max((top["train"] / totals["train"]).max(), (top["test"] / totals["test"]).max())
        b.xaxis.set_major_locator(MultipleLocator(0.05 if largest > 0.12 else 0.02))
        b.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        b.legend(loc="lower right", fontsize=8.5)
    axes[-1, 0].set_xlabel("Week (shaded: training, validation, test)")
    fig.tight_layout(h_pad=1.5, w_pad=2)
    return fig


def embedding_map(results: Path, file_type: str = "Dot_Net", run: str = "zerodrift") -> plt.Figure:
    """Small multiples of the UMAP map: one panel per common family, then clean vs malware, then the challenge set."""
    m = pl.read_csv(results / "embedding_map" / file_type / f"{run}.csv", schema_overrides={"family": pl.String})
    train, challenge = m.filter(pl.col("split") == "train"), m.filter(pl.col("split") == "challenge")
    families = [g for g in train["group"].unique(maintain_order=True) if g not in ("benign", "other malware")]
    fig, axes = plt.subplots(2, 5, figsize=(9, 4.3), sharex=True, sharey=True)
    background = {"color": "#d9d9d9", "s": 1.5, "lw": 0, "rasterized": True}

    def panel(ax, title: str) -> None:
        ax.scatter(train["x"], train["y"], **background)
        ax.set_title(title, fontsize=9)
        ax.set(xticks=[], yticks=[])
        ax.grid(False)

    for ax, name in zip(axes.flat, families):
        part = train.filter(pl.col("group") == name)
        panel(ax, f"{name} ({len(part):,})")
        ax.scatter(part["x"], part["y"], s=2.5, lw=0, color=BLUE, rasterized=True)
    ax = axes.flat[len(families)]
    panel(ax, "Clean and malware")
    for label, color, name in ((0, AQUA, "Clean"), (1, BLUE, "Malware")):
        part = train.filter(pl.col("label") == label)
        ax.scatter(part["x"], part["y"], s=1.5, lw=0, color=color, label=name, rasterized=True)
    ax.legend(loc="upper left", fontsize=7.5, markerscale=5, handletextpad=0.1, borderaxespad=0.1)
    ax = axes.flat[len(families) + 1]
    panel(ax, "Challenge files")
    for flagged, color, name in ((True, BLUE, "Caught"), (False, ORANGE, "Missed")):
        part = challenge.filter(pl.col("flagged") == flagged)
        ax.scatter(part["x"], part["y"], s=7, lw=0.4, ec="white", color=color, label=f"{name} ({len(part)})")
    ax.legend(loc="upper left", fontsize=7.5, markerscale=1.5, handletextpad=0.1, borderaxespad=0.1)
    for extra in axes.flat[len(families) + 2 :]:
        extra.axis("off")
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    return fig


def challenge_threshold(results: Path, file_type: str = "Dot_Net") -> plt.Figure:
    """Malware caught when more false alarms are allowed, on the challenge set and on the test weeks."""
    curve = pl.read_csv(results / "error_analysis" / file_type / "threshold_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (metric, title) in zip(axes, {"challenge_detection": "Challenge malware caught", "test_tpr": "Test malware caught"}.items()):
        for run, (name, color) in MODELS.items():
            part = curve.filter(pl.col("model") == run)
            if len(part):
                ax.plot(part["val_fpr"], part[metric], color=color, marker="o", ms=5, label=name)
        ax.axvline(0.01, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
        ax.text(0.0108, 0.62, "Our threshold\n1% FPR", color=MUTED, fontsize=9, va="bottom")
        ax.set(title=title, xscale="log", xlabel="False alarms allowed on the validation weeks", ylim=(0.6, 1.01))
        ax.set_xticks([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1], ["0.1%", "0.2%", "0.5%", "1%", "2%", "5%", "10%"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("Axis starts at 60%")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def challenge_groups(results: Path, file_type: str = "Dot_Net") -> plt.Figure:
    """Share of challenge files caught in each group, for both models. The file count is next to each group."""
    groups = pl.read_csv(results / "error_analysis" / file_type / "groups.csv")
    titles = {"av_group": "Antivirus engines that detect it today", "family_known": "Family label",
              "signature": "Digital signature", "period": "When it was first seen"}
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2), sharex=True)
    for ax, (grouping, title) in zip(axes.flat, titles.items()):
        part = groups.filter(pl.col("grouping") == grouping)
        names = [f"{g} ({n})" for g, n in zip(part["group"], part["files"])]
        for i, (run, (name, color)) in enumerate(MODELS.items()):
            if f"detected_{run}" not in part.columns:
                continue
            bars = ax.barh([y + (i - 0.5) * 0.38 for y in range(len(part))], part[f"detected_{run}"], 0.36, color=color, label=name)
            ax.bar_label(bars, labels=[f"{100 * v:.0f}%" for v in part[f"detected_{run}"]], padding=2, fontsize=8)
        ax.set(title=title, yticks=range(len(part)), xlim=(0, 1.12), xticks=[0, 0.25, 0.5, 0.75, 1])
        ax.set_yticklabels(names, fontsize=8.5)
        ax.tick_params(axis="y", colors=INK)
        ax.invert_yaxis()
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncols=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def box(ax, x: float, y: float, w: float, h: float, title: str, text: str = "", color: str = BLUE, dashed: bool = False) -> None:
    """A diagram box: tinted fill, colored edge, dark text."""
    for face, alpha, edge in ((color, 0.13, "none"), ("none", 1, color)):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=face, ec=edge, alpha=alpha, lw=1.6,
                                    ls="--" if dashed and edge != "none" else "-"))
    ax.text(x + w / 2, y + h / 2 + (0.2 if text else 0), title, ha="center", va="center", weight="bold", fontsize=9.5)
    if text:
        ax.text(x + w / 2, y + h / 2 - 0.2, text, ha="center", va="center", fontsize=8.2, color="#444444", linespacing=1.25)


def arrow(ax, start: tuple, end: tuple, dashed: bool = False) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color=MUTED, lw=1.5, ls="--" if dashed else "-", shrinkA=2, shrinkB=2))


def canvas(width: float, height: float, scale: float = 0.9) -> tuple:
    fig, ax = plt.subplots(figsize=(width * scale, height * scale))
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def workflow(cfg: dict) -> plt.Figure:
    """The whole system, from the published data to the outputs."""
    fig, ax = canvas(10, 8.6)
    rows = [(7.2, "DATA", AQUA), (5.35, "PREPARE", AQUA), (3.5, "TRAIN", BLUE), (1.75, "EVALUATE", ORANGE), (0.1, "OUTPUTS", VIOLET)]
    for y, name, color in rows:
        ax.text(0.12, y + 0.6, name, rotation=90, ha="center", va="center", weight="bold", color=MUTED, fontsize=8.5)
        ax.plot([0.35, 0.35], [y, y + 1.2], color=color, lw=4, solid_capstyle="butt")
    box(ax, 0.6, 7.2, 2.8, 1.2, "EMBER2024", "numeric features only\n.NET, Win64, challenge", AQUA)
    box(ax, 3.9, 7.2, 2.8, 1.2, "Vectorize", "2,568 numbers per file\nremove repeated files", AQUA)
    box(ax, 7.2, 7.2, 2.7, 1.2, "Arrays + metadata", "one row per file\nlabel, family, week", AQUA)
    d = cfg["data"]
    weeks = "train {}-{}, validate {}-{}\ntest {}-{}".format(*d["train_weeks"], *d["val_weeks"], *d["test_weeks"])
    box(ax, 5.6, 5.35, 4.3, 1.2, "Split by week", weeks, AQUA)
    box(ax, 0.6, 5.35, 4.3, 1.2, "Scale (training weeks only)", f"signed log, standardize\nclip to ±{d['clip']:.0f}", AQUA)
    box(ax, 0.6, 3.5, 4.3, 1.2, "ZeroDrift (PyTorch)", "residual network\nearly stopping on validation", BLUE)
    box(ax, 5.6, 3.5, 4.3, 1.2, "LightGBM", "published settings\nraw features", ORANGE)
    box(ax, 0.6, 1.75, 9.3, 1.2, "One evaluation for every model", "threshold at 1% FPR from validation weeks\nTPR at 1% and 0.1% FPR, ROC-AUC, weekly scores, challenge set", ORANGE)
    box(ax, 0.6, 0.1, 2.8, 1.2, "Results (CSV)", "tables and figures", VIOLET)
    box(ax, 3.9, 0.1, 2.8, 1.2, "Checkpoint", "weights, scaler\nthreshold", VIOLET)
    box(ax, 7.2, 0.1, 2.7, 1.2, "Analysis and updates", "embedding map, error analysis\ncontinual updates, demo", VIOLET)
    for start, end in (((3.4, 7.8), (3.9, 7.8)), ((6.7, 7.8), (7.2, 7.8)), ((8.5, 7.2), (8.5, 6.55)), ((5.6, 5.95), (4.9, 5.95)),
                       ((2.75, 5.35), (2.75, 4.7)), ((7.75, 5.35), (7.75, 4.7)), ((2.75, 3.5), (2.75, 2.95)), ((7.75, 3.5), (7.75, 2.95)),
                       ((2.0, 1.75), (2.0, 1.3)), ((5.3, 1.75), (5.3, 1.3))):
        arrow(ax, start, end)
    arrow(ax, (6.7, 0.7), (7.2, 0.7))
    return fig


def model_architecture(cfg: dict, in_dim: int = 2568) -> plt.Figure:
    """The ZeroDrift network and the inside of one residual block."""
    m = cfg["model"]
    dims = m["block_dims"]
    fig, ax = canvas(10, 4.6)
    steps = [("Input", f"{in_dim:,}", AQUA), ("Linear", f"{dims[0]}", BLUE)] + [(f"Block {i}", f"{d}", BLUE) for i, d in enumerate(dims, 1)]
    steps += [("Embedding", f"{m['embedding_dim']}", VIOLET), ("Score", "1", ORANGE)]
    w, gap = 1.06, 0.2
    for i, (name, size, color) in enumerate(steps):
        x = 0.05 + i * (w + gap)
        box(ax, x, 3.2, w, 1.1, name, size, color)
        if i:
            arrow(ax, (x - gap - 0.02, 3.75), (x + 0.02, 3.75))
    ax.text(0.05, 2.45, "Inside one residual block", weight="bold", fontsize=9.5)
    parts = ["BatchNorm", "Linear", "ReLU", "Dropout", "Linear", "Dropout"]
    for i, name in enumerate(parts):
        x = 0.75 + i * 1.3
        box(ax, x, 1.15, 1.06, 0.75, name, "", BLUE)
        arrow(ax, (x - 0.26, 1.52), (x + 0.02, 1.52))
    ax.text(0.28, 1.52, "in", ha="center", va="center", color=MUTED)
    arrow(ax, (8.29, 1.52), (8.62, 1.52))
    ax.text(8.8, 1.52, "+", ha="center", va="center", fontsize=15, weight="bold")
    arrow(ax, (8.95, 1.52), (9.45, 1.52))
    ax.text(9.65, 1.52, "out", ha="center", va="center", color=MUTED)
    ax.plot([0.45, 0.45, 8.8], [1.45, 0.45, 0.45], color=MUTED, lw=1.5)
    arrow(ax, (8.8, 0.45), (8.8, 1.36))
    ax.text(4.6, 0.55, "shortcut: adds the input to the result", ha="center", va="bottom", color=MUTED, fontsize=9)
    return fig


def time_split(cfg: dict) -> plt.Figure:
    """The weeks used by the main experiment and by the two drift windows."""
    d = cfg["data"]
    rows = {"Main experiment": d, "Drift: old window": cfg["drift_horizon"]["old"], "Drift: recent window": cfg["drift_horizon"]["recent"]}
    parts = {"train_weeks": ("Training", BLUE), "val_weeks": ("Validation", AQUA), "test_weeks": ("Test", ORANGE)}
    fig, ax = plt.subplots(figsize=(9, 2.4))
    for y, weeks in enumerate(rows.values()):
        for key, (name, color) in parts.items():
            first, last = weeks[key]
            ax.barh(y, last - first + 1, left=first - 0.5, height=0.55, color=color, edgecolor="white", lw=2, label=name if y == 0 else None)
            if last - first >= 11:
                ax.text((first + last) / 2, y, f"{first}-{last}", ha="center", va="center", color="white", weight="bold", fontsize=9)
    ax.set(yticks=range(len(rows)), yticklabels=rows, xlim=(0.5, 64.5), xticks=[1, 13, 17, 37, 49, 53, 64], xlabel="Week (1 = late September 2023, 64 = mid December 2024)")
    ax.tick_params(axis="y", colors=INK)
    ax.grid(False)
    ax.invert_yaxis()
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncols=3)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig


def draw_all(cfg: dict, results: Path, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    with plt.rc_context(STYLE):
        figures = {
            "workflow": workflow(cfg), "model_architecture": model_architecture(cfg), "time_split": time_split(cfg),
            "training_curves_dotnet": training_curves(results), "tuning_loss_dotnet": tuning_loss(results),
            "main_results": main_results(results), "weekly_results": weekly_results(results), "drift_year": drift_year(results),
            "embedding_map": embedding_map(results), "challenge_threshold": challenge_threshold(results),
            "challenge_groups": challenge_groups(results), "data_overview": data_overview(results),
            "continual": continual_lines(results), "label_budget": label_budget(results),
            "calibration": calibration(results), "drift_cause": drift_cause_bars(results),
        }
        for name, fig in figures.items():
            if fig is None:
                continue
            fig.savefig(out / f"{name}.png", dpi=200, facecolor="white")
            plt.close(fig)
            written.append(out / f"{name}.png")
    return written


if __name__ == "__main__":
    cfg = load_config()
    for path in draw_all(cfg, REPO_ROOT / cfg["paths"]["results"], REPO_ROOT / cfg["paths"]["figures"]):
        print(path.relative_to(REPO_ROOT))
