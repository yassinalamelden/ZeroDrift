"""Shared test data: a synthetic stream with a known change (WP4), and a tiny, learnable stand-in for one
file type (WP5, WP6)."""
import json
import zipfile

import numpy as np
import polars as pl
import pytest
import torch

from data.preprocess import get_scaler
from eval.evaluate import save_scores, threshold_at_fpr
from models.checkpoint import checkpoint_path, save_checkpoint
from models.resmlp import build_model
from utils.config import load_config

@pytest.fixture
def stream_cfg(tmp_path):
    """Build balanced weeks in the same on-disk format as the processed data."""
    cfg = load_config()
    for name in ("processed", "results", "checkpoints"):
        cfg["paths"][name] = str(tmp_path / name)
    folder = tmp_path / "processed" / cfg["data"]["file_type"]
    folder.mkdir(parents=True)
    for block, (name, weeks) in enumerate((("train", range(1, 53)), ("test", range(53, 65)))):
        rng = np.random.default_rng([42, block, 4])
        week = np.repeat(np.array(weeks, dtype=np.int16), 100)
        label = (np.arange(len(week)) % 2).astype(np.int8)
        X = np.zeros((len(week), 710), dtype=np.float32)
        X[:, 10:20] = rng.normal(size=(len(week), 10))
        X[:, [2, 3, 4, 5, 6, 701, 702]] = rng.integers(0, 3, (len(week), 7))
        X[:, 10] += 6 * label * (week <= 30)
        X[:, 11] += 6 * label * (week > 30)
        np.save(folder / f"X_{name}.npy", X)
        pl.DataFrame({"sha256": [f"{name}{i}" for i in range(len(week))],
                      "week": week, "label": label}).write_parquet(folder / f"meta_{name}.parquet")
    cfg["model"].update(block_dims=[16], embedding_dim=8)
    cfg["train"].update(epochs=8, batch_size=64, lr=0.01)
    cfg["continual"].update(calibration_share=0.2, train_shares=[0.2], main_share=0.2, min_benign=20,
                            finetune_epochs=5, finetune_lr=0.01, finetune_batch_size=32, seeds=[42])
    cfg["lgbm"]["rounds"] = 10
    cfg["lgbm"]["params"].update(num_threads=2, min_data_in_leaf=10)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield cfg
    finally:
        torch.set_num_threads(threads)


FAMILIES = ("alpha", "beta", "gamma", None)
DIM = 12


def _rows(name: str, weeks: range, per_week: int, rng: np.random.Generator) -> tuple[np.ndarray, pl.DataFrame]:
    week = np.repeat(np.array(weeks, dtype=np.int16), per_week)
    label = np.ones(len(week), np.int8) if name == "challenge" else (np.arange(len(week)) % 2).astype(np.int8)
    family = [FAMILIES[(i // 2) % len(FAMILIES)] if lab else None for i, lab in enumerate(label)]  # cycles over malware
    X = rng.normal(size=(len(week), DIM)).astype(np.float32)
    X[:, 0] += 4 * label
    for i, f in enumerate(family):
        if f is not None:
            X[i, 1 + FAMILIES.index(f)] += 6  # each family has its own direction
    meta = pl.DataFrame({"sha256": [f"{name}{i:05d}" for i in range(len(week))], "label": label, "family": family, "week": week},
                        schema_overrides={"family": pl.String})
    return X, meta


@pytest.fixture
def tiny(tmp_path):
    """Config, data, a trained checkpoint 'zerodrift', saved LightGBM-like scores and a challenge archive."""
    cfg = load_config()
    folder = tmp_path / "processed" / "Dot_Net"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name, weeks, per_week in (("train", range(1, 53), 20), ("test", range(53, 65), 20), ("challenge", range(1, 65), 2)):
        X, meta = _rows(name, weeks, per_week, rng)
        np.save(folder / f"X_{name}.npy", X)
        meta.write_parquet(folder / f"meta_{name}.parquet")
    cfg["paths"].update(processed=str(tmp_path / "processed"), results=str(tmp_path / "results"),
                        checkpoints=str(tmp_path / "ckpt"), data_root=str(tmp_path / "raw"))
    cfg["model"].update(block_dims=[16, 8], embedding_dim=8)
    cfg["data"]["family_class_min"] = 5

    # Train a few quick steps so the scores mean something
    from data.dataset import load_split

    scaler = get_scaler(cfg)
    torch.manual_seed(0)
    model = build_model(cfg, DIM)
    train = load_split(cfg, "train")
    x, y = torch.from_numpy(scaler.transform(train.X[:])), torch.from_numpy(train.y.astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(60):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x)[0], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        scores = {s: model(torch.from_numpy(scaler.transform(load_split(cfg, s).X[:])))[0].double().numpy()
                  for s in ("val", "test", "challenge")}
    val = load_split(cfg, "val")
    save_checkpoint(checkpoint_path(cfg, "zerodrift"), model.state_dict(), cfg, scaler,
                    threshold_at_fpr(scores["val"][val.y == 0], 0.01), epoch=1)
    save_scores(cfg, "lgbm", {s: v + rng.normal(scale=0.5, size=len(v)) for s, v in scores.items()})

    # The challenge archive: the same files, as raw records with the tags the arrays leave out
    raw = tmp_path / "raw"
    raw.mkdir()
    meta = pl.read_parquet(folder / "meta_challenge.parquet")
    with zipfile.ZipFile(raw / "challenge.zip", "w") as zf:
        for week, part in meta.group_by("week", maintain_order=True):
            lines = []
            for i, r in enumerate(part.iter_rows(named=True)):
                record = {"sha256": r["sha256"], "file_type": "Dot_Net", "label": 1, "family": r["family"],
                          "detection_ratio": f"{5 + 20 * (i % 2)}/70", "authenticode": {"num_certs": i % 2}, "behavior": []}
                lines.append(json.dumps(record))
            lines.append(json.dumps({"sha256": "other", "file_type": "Win64", "detection_ratio": "1/1", "authenticode": {"num_certs": 0}, "behavior": []}))
            zf.writestr(f"week{week[0]:02d}_challenge_malicious.jsonl", "\n".join(lines) + "\n")
    return cfg
