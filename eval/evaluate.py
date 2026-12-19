"""WP2: one evaluation for every model, so all numbers are comparable.

Each model saves its scores once, then this file computes the metrics from them:

    save_scores(cfg, "lgbm", {"val": ..., "test": ..., "challenge": ...})
    python -m eval.evaluate lgbm --csv baselines

A score can be any number where higher means more likely malicious. Output:
    results/<csv>.csv                        one summary row per evaluation
    results/weekly/<file_type>/<run>.csv     one row per test week, for the drift chart
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from data.dataset import load_split
from utils.config import REPO_ROOT, load_config
from utils.results import log_metrics

SPLITS = ("val", "test", "challenge")


def threshold_at_fpr(benign_scores: np.ndarray, fpr: float) -> float:
    """Lowest threshold that flags at most this share of benign files. Flagged means score > threshold."""
    allowed = int(fpr * len(benign_scores) + 1e-9)  # the epsilon absorbs float error, e.g. 0.29 * 100
    return float(np.sort(benign_scores)[::-1][allowed])


def tpr_at_fpr(y: np.ndarray, scores: np.ndarray, fpr: float) -> float:
    return float((scores[y == 1] > threshold_at_fpr(scores[y == 0], fpr)).mean())


def rates(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """TPR, FPR and F1 of the decisions at a fixed threshold."""
    flagged = scores > threshold
    tp, fp, fn = (flagged & (y == 1)).sum(), (flagged & (y == 0)).sum(), (~flagged & (y == 1)).sum()
    return {"tpr": float(tp / (y == 1).sum()), "fpr": float(fp / (y == 0).sum()), "f1": float(2 * tp / (2 * tp + fp + fn))}


def area_under_time(values: list[float]) -> float:
    """AUT: the average of a weekly metric over time (trapezoid rule). 1.0 is perfect."""
    v = np.asarray(values)
    return float(((v[1:] + v[:-1]) / 2).mean())


def scores_path(cfg: dict, run: str) -> Path:
    return REPO_ROOT / cfg["paths"]["results"] / "scores" / cfg["data"]["file_type"] / f"{run}.parquet"


def save_scores(cfg: dict, run: str, scores: dict[str, np.ndarray]) -> Path:
    """Save one model's scores. Each array must follow the row order of load_split(cfg, split)."""
    if set(scores) != set(SPLITS):
        raise ValueError(f"Need scores for {SPLITS}, got {tuple(scores)}")
    tables = []
    for split in SPLITS:
        meta, s = load_split(cfg, split).meta, np.asarray(scores[split], dtype=np.float64)
        if s.shape != (len(meta),):
            raise ValueError(f"{split}: expected {len(meta)} scores, got shape {s.shape}")
        if not np.isfinite(s).all():
            raise ValueError(f"{split}: NaN or infinite scores")
        tables.append(meta.select("sha256", pl.lit(split).alias("split"), "week", "label", pl.Series("score", s)))
    path = scores_path(cfg, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.concat(tables).write_parquet(path)
    return path


def evaluate(scores: pl.DataFrame, threshold_fpr: float = 0.01) -> tuple[dict, list[dict]]:
    """Return the summary metrics and one row per test week.

    The decision threshold comes from the validation weeks only. Metrics named *_at_1fpr and *_at_01fpr
    read the ROC curve of the split itself, as papers do, so they do not depend on that threshold.
    """
    part = {s: scores.filter(pl.col("split") == s) for s in SPLITS}
    y = {s: t["label"].to_numpy() for s, t in part.items()}
    p = {s: t["score"].to_numpy() for s, t in part.items()}
    threshold = threshold_at_fpr(p["val"][y["val"] == 0], threshold_fpr)

    weekly = []
    week = part["test"]["week"].to_numpy()
    for w in np.unique(week):
        yw, pw = y["test"][week == w], p["test"][week == w]
        weekly.append({"week": int(w), "tpr_at_1fpr": tpr_at_fpr(yw, pw, 0.01), **rates(yw, pw, threshold)})

    at_threshold = rates(y["test"], p["test"], threshold)
    summary = {
        "val_tpr_at_1fpr": tpr_at_fpr(y["val"], p["val"], 0.01),
        "val_tpr_at_01fpr": tpr_at_fpr(y["val"], p["val"], 0.001),
        "test_tpr_at_1fpr": tpr_at_fpr(y["test"], p["test"], 0.01),
        "test_tpr_at_01fpr": tpr_at_fpr(y["test"], p["test"], 0.001),
        "test_roc_auc": float(roc_auc_score(y["test"], p["test"])),
        "threshold": threshold,
        **{f"test_{k}": v for k, v in at_threshold.items()},
        "aut_f1": area_under_time([r["f1"] for r in weekly]),
        "aut_tpr_at_1fpr": area_under_time([r["tpr_at_1fpr"] for r in weekly]),
        "challenge_detection": float((p["challenge"] > threshold).mean()),
        # Uses the test benign files to set the threshold. Only for comparison with other work.
        "challenge_detection_test_threshold": float(
            (p["challenge"] > threshold_at_fpr(p["test"][y["test"] == 0], threshold_fpr)).mean()
        ),
    }
    return summary, weekly


def evaluate_run(cfg: dict, run: str, csv_name: str) -> dict:
    """Evaluate saved scores and write the summary row and the weekly table."""
    summary, weekly = evaluate(pl.read_parquet(scores_path(cfg, run)), cfg["eval"]["threshold_fpr"])
    results, file_type = REPO_ROOT / cfg["paths"]["results"], cfg["data"]["file_type"]
    weekly_path = results / "weekly" / file_type / f"{run}.csv"
    weekly_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(weekly).write_csv(weekly_path)
    log_metrics(results / f"{csv_name}.csv", run, summary, file_type=file_type)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the saved scores of one run")
    parser.add_argument("run")
    parser.add_argument("--csv", required=True, help="summary file in results/, e.g. baselines, zerodrift, ablation")
    args = parser.parse_args()
    for name, value in evaluate_run(load_config(), args.run, args.csv).items():
        print(f"{name:36s}{value:.4f}")
