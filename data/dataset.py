"""WP1: load splits and batches from the arrays made by scripts/download_data.py.

    split = load_split(cfg, "val")       # split.X (memory-mapped, raw), split.y, split.meta
    loader = make_loader(cfg, "train")   # yields (x, y, rows); x is scaled

`rows` are row numbers inside the split: split.meta[rows] gives the family, week and sha256.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler

from data.preprocess import Scaler, get_scaler
from utils.config import REPO_ROOT
from utils.seed import make_generator, seed_worker

SPLITS = ("train", "val", "test", "challenge")


def processed_dir(cfg: dict) -> Path:
    return REPO_ROOT / cfg["paths"]["processed"] / cfg["data"]["file_type"]


@dataclass
class Split:
    X: np.ndarray  # raw features, read from disk on demand
    y: np.ndarray  # 1 = malicious, 0 = benign
    meta: pl.DataFrame


def load_split(cfg: dict, split: str) -> Split:
    """Training and validation are different weeks of the same file; the other splits have their own."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    folder = processed_dir(cfg)
    name = "train" if split == "val" else split
    X = np.load(folder / f"X_{name}.npy", mmap_mode="r")
    meta = pl.read_parquet(folder / f"meta_{name}.parquet")
    if split != "challenge":  # the challenge files span all weeks
        first, last = cfg["data"][f"{split}_weeks"]
        # Rows are stored in week order, so a range of weeks is one block that stays memory-mapped.
        start, stop = np.searchsorted(meta["week"].to_numpy(), [first, last + 1])
        X, meta = X[start:stop], meta[int(start) : int(stop)]
        if not len(meta):
            raise ValueError(f"No {split} rows in weeks {first}-{last}")
    return Split(X, meta["label"].to_numpy(), meta)


class FeatureDataset(Dataset):
    """Reads and scales a whole batch at once, which is much faster than row by row."""

    def __init__(self, split: Split, scaler: Scaler):
        self.split, self.scaler = split, scaler

    def __len__(self) -> int:
        return len(self.split.y)

    def __getitem__(self, rows: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = np.sort(rows)  # read the disk in order
        x = self.scaler.transform(self.split.X[rows])
        y = self.split.y[rows].astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(rows)


def make_loader(cfg: dict, split: str, scaler: Scaler | None = None) -> DataLoader:
    """Training batches are shuffled with the config seed. Other splits keep their order and every row."""
    dataset = FeatureDataset(load_split(cfg, split), scaler or get_scaler(cfg))
    train = split == "train"
    generator = make_generator(cfg["seed"])
    sampler = RandomSampler(dataset, generator=generator) if train else SequentialSampler(dataset)
    return DataLoader(
        dataset,
        sampler=BatchSampler(sampler, cfg["train"]["batch_size"], drop_last=train),
        batch_size=None,  # the sampler already makes the batches
        num_workers=cfg["data"]["num_workers"],
        worker_init_fn=seed_worker,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )
