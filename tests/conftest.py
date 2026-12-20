"""Shared synthetic stream with a known change in the predictive feature."""
import numpy as np
import polars as pl
import pytest
import torch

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
