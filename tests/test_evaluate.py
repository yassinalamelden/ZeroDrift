import csv

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import f1_score, roc_curve

from eval.evaluate import area_under_time, evaluate, evaluate_run, rates, save_scores, threshold_at_fpr, tpr_at_fpr
from utils.results import log_metrics


def test_threshold_by_hand():
    benign = np.arange(100) / 100  # 0.00 ... 0.99
    t = threshold_at_fpr(benign, 0.05)
    assert (benign > t).sum() == 5
    assert tpr_at_fpr(np.r_[np.zeros(100), np.ones(4)], np.r_[benign, 0.5, 0.94, 0.95, 1.0], 0.05) == 0.5


def test_ties_never_exceed_the_allowed_fpr():
    benign = np.r_[np.zeros(90), np.ones(10)]  # 10% share the top score
    assert (benign > threshold_at_fpr(benign, 0.05)).mean() == 0


@pytest.mark.parametrize("fpr", [0.01, 0.001])
@pytest.mark.parametrize("decimals", [2, 8])  # 2 decimals gives many ties
def test_tpr_matches_sklearn(fpr, decimals):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 20_000)
    s = np.round(rng.normal(y * 2.0, 1), decimals)
    curve_fpr, curve_tpr, _ = roc_curve(y, s, drop_intermediate=False)
    assert tpr_at_fpr(y, s, fpr) == pytest.approx(curve_tpr[curve_fpr <= fpr].max())


def test_rates_by_hand_and_against_sklearn():
    y, s = np.array([1, 1, 1, 0, 0]), np.array([0.9, 0.8, 0.1, 0.7, 0.2])
    r = rates(y, s, 0.5)
    assert r == pytest.approx({"tpr": 2 / 3, "fpr": 0.5, "f1": f1_score(y, s > 0.5)})


def test_area_under_time():
    assert area_under_time([1, 1, 1]) == 1
    assert area_under_time([1.0, 0.5, 0.0]) == 0.5


def make_scores(test_shift=0.0):
    """Test benign scores can be shifted, which must not move the threshold."""
    rng = np.random.default_rng(0)
    parts = []
    for split, weeks, labels in (("val", [49, 50], [0, 1]), ("test", [53, 54, 55], [0, 1]), ("challenge", [1, 60], [1])):
        for w in weeks:
            for label in labels:
                s = rng.normal(3 * label, 1, 500) + (test_shift if split == "test" and label == 0 else 0)
                parts.append(pl.DataFrame({"split": split, "week": w, "label": label, "score": s}))
    return pl.concat(parts)


def test_threshold_ignores_test_data():
    a, _ = evaluate(make_scores())
    b, _ = evaluate(make_scores(test_shift=1.0))
    assert a["threshold"] == b["threshold"] and a["challenge_detection"] == b["challenge_detection"]
    assert b["test_fpr"] > a["test_fpr"]
    assert a["challenge_detection_test_threshold"] != b["challenge_detection_test_threshold"]


def test_weekly_rows_match_the_weeks_alone():
    scores = make_scores()
    summary, weekly = evaluate(scores)
    assert [r["week"] for r in weekly] == [53, 54, 55]
    w = scores.filter((pl.col("split") == "test") & (pl.col("week") == 54))
    y, s = w["label"].to_numpy(), w["score"].to_numpy()
    assert weekly[1]["f1"] == pytest.approx(f1_score(y, s > summary["threshold"]))
    assert weekly[1]["tpr_at_1fpr"] == tpr_at_fpr(y, s, 0.01)


@pytest.fixture
def cfg(tmp_path):
    folder = tmp_path / "processed" / "Dot_Net"
    folder.mkdir(parents=True)
    for name, weeks in (("train", range(1, 53)), ("test", range(53, 65)), ("challenge", range(1, 65))):
        week = np.repeat(np.array(weeks, dtype=np.int16), 20)
        label = np.ones(len(week), np.int8) if name == "challenge" else (np.arange(len(week)) % 2).astype(np.int8)
        np.save(folder / f"X_{name}.npy", np.zeros((len(week), 2), np.float32))
        pl.DataFrame({"sha256": [f"{name}{i}" for i in range(len(week))], "week": week, "label": label}).write_parquet(
            folder / f"meta_{name}.parquet"
        )
    return {"paths": {"processed": str(tmp_path / "processed"), "results": str(tmp_path / "results")},
            "data": {"file_type": "Dot_Net", "train_weeks": [1, 48], "val_weeks": [49, 52], "test_weeks": [53, 64]},
            "eval": {"threshold_fpr": 0.01}}


def test_scores_to_csv_end_to_end(cfg, tmp_path):
    perfect = {"val": np.tile([0.0, 1.0], 40), "test": np.tile([0.0, 1.0], 120), "challenge": np.ones(1280)}
    save_scores(cfg, "perfect", perfect)
    summary = evaluate_run(cfg, "perfect", "baselines")
    assert summary["test_tpr_at_1fpr"] == summary["test_roc_auc"] == summary["challenge_detection"] == summary["aut_f1"] == 1
    with open(tmp_path / "results" / "baselines.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["run"] == "perfect" and row["file_type"] == "Dot_Net" and float(row["test_fpr"]) == 0
    assert len(pl.read_csv(tmp_path / "results" / "weekly" / "Dot_Net" / "perfect.csv")) == 12


def test_bad_scores_are_rejected(cfg):
    good = {"val": np.zeros(80), "test": np.zeros(240), "challenge": np.zeros(1280)}
    with pytest.raises(ValueError, match="expected 240"):
        save_scores(cfg, "x", good | {"test": np.zeros(239)})
    with pytest.raises(ValueError, match="NaN"):
        save_scores(cfg, "x", good | {"val": np.full(80, np.nan)})
    with pytest.raises(ValueError, match="Need scores"):
        save_scores(cfg, "x", {"val": np.zeros(80)})


def test_csv_stays_aligned_when_columns_change(tmp_path):
    path = tmp_path / "r.csv"
    log_metrics(path, "a", {"auc": 0.9})
    log_metrics(path, "b", {"f1": 0.8, "auc": 0.7})
    log_metrics(path, "c", {"f1": 0.6})
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["run"], r["auc"], r["f1"]) for r in rows] == [("a", "0.9", ""), ("b", "0.7", "0.8"), ("c", "", "0.6")]
