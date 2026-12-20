import csv
import sys

import numpy as np
import polars as pl
import pytest

import train.drift_horizon as dh
from data.dataset import load_split
from utils.config import load_config


@pytest.fixture
def cfg(tmp_path):
    """Tiny data where the feature that gives the label away fades after week 30."""
    cfg = load_config()
    folder = tmp_path / "processed" / "Dot_Net"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name, weeks in (("train", range(1, 53)), ("test", range(53, 65))):
        week = np.repeat(np.array(weeks, dtype=np.int16), 40)
        label = (np.arange(len(week)) % 2).astype(np.int8)
        X = np.zeros((len(week), 710), dtype=np.float32)  # mostly constant: 480 rows are too few to learn through noise
        X[:, 10:20] = rng.normal(size=(len(week), 10))
        X[:, [2, 3, 4, 5, 6, 701, 702]] = rng.integers(0, 3, (len(week), 7))
        X[:, 10] += 6 * label * (week <= 30)
        X[:, 11] += 6 * label * (week > 30)
        np.save(folder / f"X_{name}.npy", X)
        pl.DataFrame({"sha256": [f"{name}{i}" for i in range(len(week))], "week": week, "label": label}).write_parquet(
            folder / f"meta_{name}.parquet"
        )
    cfg["paths"].update(processed=str(tmp_path / "processed"), results=str(tmp_path / "results"))
    cfg["model"].update(block_dims=[16], embedding_dim=8)
    cfg["train"].update(epochs=8, batch_size=64, lr=0.01)
    cfg["lgbm"].update(rounds=10)
    cfg["lgbm"]["params"].update(num_threads=2, min_data_in_leaf=10)
    return cfg


def test_test_weeks_span_both_files(cfg):
    old = dh.window_config(cfg, cfg["drift_horizon"]["old"])
    weeks = np.concatenate([load_split(c, s).meta["week"].to_numpy() for c, s in dh.test_parts(old)])
    assert sorted(set(weeks)) == list(range(17, 65)) and len(weeks) == 48 * 40


def test_windows_have_the_same_size(cfg):
    windows = [dh.window_config(cfg, w)["data"] for w in cfg["drift_horizon"].values()]
    for split in ("train_weeks", "val_weeks"):
        assert len({d[split][1] - d[split][0] for d in windows}) == 1


def test_overlapping_weeks_are_rejected(cfg):
    with pytest.raises(ValueError, match="order"):
        dh.window_config(cfg, {"train_weeks": [1, 12], "val_weeks": [12, 16], "test_weeks": [17, 64]})


def test_old_models_age_and_recent_ones_do_not(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(dh, "load_config", lambda: cfg)
    monkeypatch.setattr(sys, "argv", ["drift_horizon"])
    dh.main()
    with open(tmp_path / "results" / "drift_horizon.csv", newline="") as f:
        rows = {(r["run"], r["test_weeks"]): float(r["roc_auc"]) for r in csv.DictReader(f)}
    assert len(rows) == 10  # 2 models x (4 blocks + 1 block)
    for model in ("zerodrift", "lgbm"):
        assert rows[f"horizon_old_{model}", "17-28"] > 0.95
        assert rows[f"horizon_old_{model}", "53-64"] < 0.75
        assert rows[f"horizon_recent_{model}", "53-64"] > 0.95
    weekly = pl.read_csv(tmp_path / "results" / "weekly" / "Dot_Net" / "horizon_old_zerodrift.csv")
    assert weekly["week"].to_list() == list(range(17, 65))
    assert not (tmp_path / "processed" / "Dot_Net" / "scaler.npz").exists()
