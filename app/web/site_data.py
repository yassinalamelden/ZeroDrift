"""Every number the website shows, read from results/ at start-up. Nothing on the site is typed by hand.

    python -m app.web.site_data            # print the JSON the page receives, to check it

The page asks for it at /api/site. Each block names the files it comes from, and the page shows that source.
"""
import argparse
import json
import re
from pathlib import Path

import polars as pl

from utils.config import REPO_ROOT, load_config

FILE_TYPES = {"Dot_Net": ".NET", "Win64": "Win64"}
MODELS = {"zerodrift": "ZeroDrift", "lgbm": "LightGBM"}
METRICS = (  # results table rows: key, name, note, format
    ("test_tpr_at_1fpr", "TPR at 1% FPR", "test weeks 53-64", "pct2"),
    ("test_tpr_at_01fpr", "TPR at 0.1% FPR", "test weeks 53-64", "pct2"),
    ("test_roc_auc", "ROC AUC", "test weeks 53-64", "dec4"),
    ("challenge_detection", "Challenge-set detection", "malware no antivirus caught when first scanned", "pct2"),
)
# Continual-learning runs drawn as bars, in this order: (run key in continual_compare.csv, label)
CONTINUAL_BARS = (
    ("random/0.01/0", "random · 1% of labels"),
    ("random/0.025/0", "random · 2.5% (headline)"),
    ("random/0.05/0", "random · 5%"),
    ("random/0.1/0", "random · 10%"),
    ("uncertainty/0.025/0", "uncertainty · 2.5%"),
    ("uncertainty/0.1/0", "uncertainty · 10%"),
    ("random_delay1/0.025/1", "random · 2.5%, 1 block late"),
    ("all_labels/0.975/0", "all labels (97.5%, ceiling)"),
)
HEADLINE_RUN = "random/0.025/0"


def _latest(path: Path, run: str, file_type: str) -> dict:
    rows = pl.read_csv(path).filter((pl.col("run") == run) & (pl.col("file_type") == file_type))
    if not len(rows):
        raise ValueError(f"{path.name} has no row for {run} on {file_type}")
    return rows.row(-1, named=True)


def results_table(results: Path) -> dict:
    """ZeroDrift and LightGBM on the test weeks and the challenge set, per file type. The winner of each row is marked."""
    out = {}
    for file_type, name in FILE_TYPES.items():
        zd, lgbm = _latest(results / "zerodrift.csv", "zerodrift", file_type), _latest(results / "baselines.csv", "lgbm", file_type)
        rows = []
        for key, label, note, fmt in METRICS:
            values = {"zerodrift": zd[key], "lgbm": lgbm[key]}
            rows.append({"key": key, "label": label, "note": note, "format": fmt, "values": values,
                         "winner": max(values, key=values.get)})
        official = _latest(results / "baselines.csv", "lgbm_official", file_type)
        out[file_type] = {"name": name, "rows": rows, "lgbm_official_tpr_at_1fpr": official["test_tpr_at_1fpr"],
                          "zerodrift_threshold": zd["threshold"]}
    return out


def weekly(results: Path) -> dict:
    """Week-by-week test results of both models, per file type."""
    out = {}
    for file_type in FILE_TYPES:
        per_model = {}
        for run in MODELS:
            table = pl.read_csv(results / "weekly" / file_type / f"{run}.csv").sort("week")
            per_model[run] = {c: table[c].to_list() for c in ("week", "tpr_at_1fpr", "fpr", "f1")}
        weeks = per_model["zerodrift"]["week"]
        if weeks != per_model["lgbm"]["week"]:
            raise ValueError(f"weekly results of {file_type} cover different weeks")
        both = [z + g for z, g in zip(per_model["zerodrift"]["tpr_at_1fpr"], per_model["lgbm"]["tpr_at_1fpr"])]
        out[file_type] = {"weeks": weeks, "models": per_model, "dip_week": weeks[both.index(min(both))]}
    return out


def horizon(results: Path) -> dict:
    """How models trained on weeks 1-12 age over the year, and what retraining on weeks 37-48 does."""
    table = pl.read_csv(results / "drift_horizon.csv")

    def blocks(run: str) -> list[dict]:
        part = table.filter(pl.col("run") == run)
        return [{"test_weeks": r["test_weeks"], "tpr_at_1fpr": r["tpr_at_1fpr"], "fpr": r["fpr"]} for r in part.iter_rows(named=True)]

    old = {m: blocks(f"horizon_old_{m}") for m in MODELS}
    recent = {m: blocks(f"horizon_recent_{m}") for m in MODELS}
    worst = max(range(len(old["zerodrift"])), key=lambda i: old["zerodrift"][i]["fpr"])
    last = {m: next(b for b in old[m] if b["test_weeks"] == recent[m][0]["test_weeks"]) for m in MODELS}
    return {
        "old": old, "recent": recent,
        "worst_block": {"test_weeks": old["zerodrift"][worst]["test_weeks"],
                        "fpr": {m: old[m][worst]["fpr"] for m in MODELS}},
        "retrain": {"test_weeks": recent["zerodrift"][0]["test_weeks"],
                    "fpr_before": {m: last[m]["fpr"] for m in MODELS},
                    "fpr_after": {m: recent[m][0]["fpr"] for m in MODELS}},
    }


def drift_cause(results: Path) -> dict:
    """The week-31 false-alarm jump of the frozen model, and how much of it five import columns explain."""
    text = (results / "drift_cause" / "findings.md").read_text(encoding="utf-8")
    baseline = float(re.search(r"Baseline FPR ([0-9.]+)", text).group(1))
    shock = float(re.search(r"Shock FPR ([0-9.]+)", text).group(1))
    columns = pl.read_csv(results / "drift_cause" / "intervention_columns.csv")
    top = columns.filter((pl.col("kind") == "top") & (pl.col("k") == 5)).row(0, named=True)
    controls = columns.filter((pl.col("kind") == "random") & (pl.col("k") == 5))
    beaten = int((controls["fraction_removed"] < top["fraction_removed"]).sum())
    return {"baseline_fpr": baseline, "shock_fpr": shock, "k": 5, "fraction_removed": top["fraction_removed"],
            "controls": len(controls), "controls_beaten": beaten, "empirical_p": (1 + len(controls) - beaten) / (1 + len(controls))}


def continual(results: Path) -> dict:
    """Frozen vs updated after the week-31 shock (weeks 33-64), and the gain of every update strategy."""
    summary = pl.read_csv(results / "continual_summary.csv").filter(pl.col("period") == "after")
    compare = pl.read_csv(results / "continual_compare.csv").filter(pl.col("period") == "after")

    def run(name: str, share: float, delay: int = 0) -> dict:
        r = summary.filter((pl.col("run") == name) & (pl.col("share") == share) & (pl.col("delay") == delay)).row(0, named=True)
        return {"tpr_at_1fpr": r["tpr_at_1fpr_mean"], "fpr": r["fpr_mean"], "labels": r["labels_total"], "seeds": r["seeds"]}

    def gain(a: str, metric: str = "tpr_at_1fpr") -> dict:
        r = compare.filter((pl.col("a") == a) & (pl.col("b") == "frozen/0/0") & (pl.col("metric") == metric)).row(0, named=True)
        return {"diff": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_holm": r["p_holm"], "weeks": r["weeks"]}

    return {
        "frozen": run("frozen", 0.0), "updated": run("random", 0.025), "threshold_only": run("threshold_only", 0.0),
        "headline": gain(HEADLINE_RUN), "headline_fpr": gain(HEADLINE_RUN, "fpr"),
        "bars": [{"run": key, "label": label, **gain(key)} for key, label in CONTINUAL_BARS],
        "shuffled": gain("shuffled_labels/0.025/0"),
    }


def challenge(results: Path, file_type: str = "Dot_Net") -> dict | None:
    """The error analysis of the challenge set, when it has been run."""
    folder = results / "error_analysis" / file_type
    if not (folder / "groups.csv").exists():
        return None
    groups = pl.read_csv(folder / "groups.csv")
    summary = _latest(results / "error_analysis.csv", "zerodrift", file_type)
    return {"groups": groups.to_dicts(), "summary": {k: v for k, v in summary.items() if k not in ("timestamp", "run")}}


def build(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    results = REPO_ROOT / cfg["paths"]["results"]
    return {
        "results": results_table(results), "weekly": weekly(results), "horizon": horizon(results),
        "drift_cause": drift_cause(results), "continual": continual(results), "challenge": challenge(results),
        "safety": "We only use pre-extracted numeric features. No binaries are downloaded or run.",
        "sources": {
            "problem": "results/drift_cause/findings.md, drift_horizon.csv",
            "results": "results/zerodrift.csv, baselines.csv",
            "drift": "results/weekly/{Dot_Net,Win64}/{zerodrift,lgbm}.csv",
            "horizon": "results/drift_horizon.csv",
            "continual": "results/continual_summary.csv, continual_compare.csv",
            "map": "results/embedding_map/Dot_Net/zerodrift.csv",
            "fails": "results/baselines.csv, error_analysis/, drift_cause/",
        },
    }


def main() -> None:
    argparse.ArgumentParser(description="Print the data of the website").parse_args()
    print(json.dumps(build(), indent=1))


if __name__ == "__main__":
    main()
