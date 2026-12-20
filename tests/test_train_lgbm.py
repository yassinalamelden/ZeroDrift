import sys

import numpy as np
import polars as pl
import pytest

import train.train_lgbm as tl
from data.dataset import load_split
from eval.evaluate import evaluate_run
from train.train_lgbm import fit, model_path, predict, prepare, score
from utils.progress import Stages, clock


@pytest.fixture
def cfg(tmp_path):
    """Tiny data set where one amount column and one code column give the label away."""
    folder = tmp_path / "processed" / "Dot_Net"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name, weeks in (("train", range(1, 53)), ("test", range(53, 65)), ("challenge", range(1, 65))):
        week = np.repeat(np.array(weeks, dtype=np.int16), 20)
        label = np.ones(len(week), np.int8) if name == "challenge" else (np.arange(len(week)) % 2).astype(np.int8)
        X = rng.normal(size=(len(week), 710)).astype(np.float32)
        X[:, [2, 3, 4, 5, 6, 701, 702]] = rng.integers(0, 3, (len(week), 7))
        X[:, 10] += 4 * label
        np.save(folder / f"X_{name}.npy", X)
        pl.DataFrame({"sha256": [f"{name}{i}" for i in range(len(week))], "week": week, "label": label}).write_parquet(
            folder / f"meta_{name}.parquet"
        )
    return {"seed": 42,
            "paths": {"processed": str(tmp_path / "processed"), "results": str(tmp_path / "results"),
                      "checkpoints": str(tmp_path / "checkpoints")},
            "data": {"file_type": "Dot_Net", "train_weeks": [1, 48], "val_weeks": [49, 52], "test_weeks": [53, 64]},
            "eval": {"threshold_fpr": 0.01},
            "lgbm": {"rounds": 5, "params": {"objective": "binary", "metric": ["auc"], "num_threads": 2, "verbosity": -1}}}


def test_training_is_reproducible_and_evaluated(cfg, tmp_path):
    a, b = fit(cfg, *prepare(cfg)), fit(cfg, *prepare(cfg))
    X = load_split(cfg, "test").X
    assert np.array_equal(a.predict(X), b.predict(X))
    assert np.array_equal(predict(a, X, chunk=7), a.predict(X))
    score(cfg, a, "lgbm")
    assert evaluate_run(cfg, "lgbm", "baselines")["test_roc_auc"] > 0.95
    assert (tmp_path / "results" / "baselines.csv").exists()


def test_rounds_override(cfg):
    assert fit(cfg, *prepare(cfg), rounds=2).num_trees() == 2


def test_models_are_kept_per_file_type(cfg):
    dot_net = model_path(cfg)
    cfg["data"]["file_type"] = "Win64"
    assert model_path(cfg) != dot_net


def test_set_option_switches_the_file_type(cfg, monkeypatch, tmp_path):
    (tmp_path / "processed" / "Dot_Net").rename(tmp_path / "processed" / "Win64")
    monkeypatch.setattr(tl, "load_config", lambda: cfg)
    monkeypatch.setattr(sys, "argv", ["train_lgbm", "--set", "data.file_type=Win64"])
    monkeypatch.setattr(tl, "REPO_ROOT", tmp_path)  # main prints the model path relative to it
    tl.main()
    assert (tmp_path / "checkpoints" / "Win64" / "lgbm.model").exists()
    assert "Win64" in (tmp_path / "results" / "baselines.csv").read_text()


def test_stages_show_what_is_done_and_left(capsys):
    stages = Stages(["A", "B"])
    stages.next()
    assert "[1/2] A" in capsys.readouterr().out
    stages.next()
    assert "left: B" in capsys.readouterr().out
    stages.finish()
    assert "left: nothing" in capsys.readouterr().out
    assert (clock(75), clock(3700)) == ("01:15", "1:01:40")
