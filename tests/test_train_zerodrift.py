import csv
import sys

import numpy as np
import polars as pl
import pytest
import torch

import train.train_zerodrift as tz
from data.dataset import CachedLoader, load_split, make_loader
from models.checkpoint import checkpoint_path, load_checkpoint
from utils.config import apply_overrides, load_config


@pytest.fixture
def cfg(tmp_path):
    """The real config on a tiny, learnable data set."""
    cfg = load_config()
    folder = tmp_path / "processed" / "Dot_Net"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name, weeks in (("train", range(1, 53)), ("test", range(53, 65)), ("challenge", range(1, 65))):
        week = np.repeat(np.array(weeks, dtype=np.int16), 20)
        label = np.ones(len(week), np.int8) if name == "challenge" else (np.arange(len(week)) % 2).astype(np.int8)
        X = rng.normal(size=(len(week), 12)).astype(np.float32)
        X[:, 0] += 5 * label
        np.save(folder / f"X_{name}.npy", X)
        pl.DataFrame({"sha256": [f"{name}{i}" for i in range(len(week))], "week": week, "label": label}).write_parquet(
            folder / f"meta_{name}.parquet"
        )
    cfg["paths"].update(processed=str(tmp_path / "processed"), results=str(tmp_path / "results"), checkpoints=str(tmp_path / "ckpt"))
    cfg["model"].update(block_dims=[32, 16], embedding_dim=8)
    cfg["train"].update(epochs=4, batch_size=64, lr=0.01)
    return cfg


def run_main(cfg, monkeypatch, *args):
    monkeypatch.setattr(tz, "load_config", lambda: cfg)
    monkeypatch.setattr(sys, "argv", ["train_zerodrift", *args])
    tz.main()


def rows_of(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_final_run_learns_and_checkpoint_gives_the_same_scores(cfg, monkeypatch, tmp_path):
    run_main(cfg, monkeypatch)
    row = rows_of(tmp_path / "results" / "zerodrift.csv")[0]
    assert float(row["test_roc_auc"]) > 0.98

    model, scaler, ckpt = load_checkpoint(checkpoint_path(cfg, "zerodrift"))
    assert ckpt["threshold"] == pytest.approx(float(row["threshold"]), abs=1e-4)
    saved = pl.read_parquet(tmp_path / "results" / "scores" / "Dot_Net" / "zerodrift.parquet").filter(pl.col("split") == "test")
    again = tz.predict(model, make_loader(cfg, "test", scaler), "cpu")
    assert np.allclose(again, saved["score"].to_numpy(), atol=1e-3)
    assert len(rows_of(tmp_path / "results" / "history" / "Dot_Net" / "zerodrift.csv")) <= 4


def test_tuning_never_reads_test_or_challenge(cfg, monkeypatch, tmp_path):
    for name in ("test", "challenge"):
        (tmp_path / "processed" / "Dot_Net" / f"X_{name}.npy").unlink()
    run_main(cfg, monkeypatch, "--tune", "--run", "t1", "--set", "model.dropout=0.1")
    row = rows_of(tmp_path / "results" / "tuning.csv")[0]
    assert row["settings"] == "model.dropout=0.1" and not any("test" in k or "challenge" in k for k in row)
    assert not (tmp_path / "results" / "zerodrift.csv").exists()


def test_same_seed_gives_the_same_run(cfg, monkeypatch, tmp_path):
    for run in ("a", "b"):
        run_main(cfg, monkeypatch, "--tune", "--run", run)
    a, b = (load_checkpoint(checkpoint_path(cfg, r))[2]["state"] for r in "ab")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_early_stopping_keeps_the_best_average_of_both_tprs(cfg, monkeypatch):
    cfg["train"].update(epochs=20, early_stopping={"patience": 2})
    # (TPR at 1%, TPR at 0.1%). Epoch 2 has the best average, epoch 3 the best TPR at 1%; a tie is not a gain.
    scores = {0.01: iter([0.50, 0.90, 0.95, 0.90, 0.99]), 0.001: iter([0.50, 0.80, 0.40, 0.80, 0.99])}
    monkeypatch.setattr(tz, "tpr_at_fpr", lambda y, s, fpr: next(scores[fpr]))
    scaler = tz.get_scaler(cfg)
    model = tz.build_model(cfg, 12)
    _, best, history = tz.fit(cfg, model, *tz.get_loaders(cfg, "cpu", scaler), "cpu")
    assert best["epoch"] == 2 and len(history) == 4


def test_cached_loader_matches_the_disk_loader(cfg):
    for split in ("train", "val"):
        disk, cached = make_loader(cfg, split), CachedLoader(cfg, split, "cpu")
        assert len(disk) == len(cached)
        for _ in range(2):  # the second epoch must match too
            for (x1, y1, r1), (x2, y2, r2) in zip(disk, cached, strict=True):
                assert torch.equal(r1, r2) and torch.equal(y1, y2) and torch.allclose(x1, x2, atol=5e-3)
    assert len(load_split(cfg, "val").y) == sum(len(r) for _, _, r in cached)


def test_overrides():
    cfg = apply_overrides(load_config(), ["train.lr=3e-4", "model.block_dims=[64, 32]", "train.epochs=5"])
    assert cfg["train"]["lr"] == 3e-4 and cfg["model"]["block_dims"] == [64, 32] and cfg["train"]["epochs"] == 5
    for bad in ("train.learning_rate=1", "nope.x=1", "train.lr", "train.epochs=many"):
        with pytest.raises(ValueError):
            apply_overrides(load_config(), [bad])
