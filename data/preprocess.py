"""WP1: feature scaling, fitted on the training weeks only.

    python -m data.preprocess    # fit and save the scaler (make_loader also does this when needed)
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

CHUNK = 10_000


@dataclass
class Scaler:
    """Signed log1p, then standardize, then clip. Each step can be switched off in the config."""

    mean: np.ndarray
    std: np.ndarray
    log_transform: bool
    clip: float
    weeks: tuple[int, int]  # training weeks the statistics come from

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = (compress(X, self.log_transform) - self.mean) / self.std
        return np.clip(X, -self.clip, self.clip, out=X)

    def save(self, path: Path) -> None:
        np.savez(path, **asdict(self))

    @classmethod
    def load(cls, path: Path) -> "Scaler":
        with np.load(path) as f:
            return cls(f["mean"], f["std"], bool(f["log_transform"]), float(f["clip"]), tuple(f["weeks"].tolist()))


def compress(X: np.ndarray, log_transform: bool) -> np.ndarray:
    """Sizes and counts reach billions; log1p brings them to a range a network can use."""
    X = np.asarray(X, dtype=np.float32)
    return np.sign(X) * np.log1p(np.abs(X)) if log_transform else X


def fit_scaler(X: np.ndarray, weeks: tuple[int, int], log_transform: bool, standardize: bool, clip: float) -> Scaler:
    """Compute mean and std in chunks, so the full array is never loaded into RAM."""
    dim = X.shape[1]
    mean, std = np.zeros(dim), np.ones(dim)
    if standardize:
        total, sq_dev = np.zeros(dim), np.zeros(dim)
        for i in range(0, len(X), CHUNK):
            total += compress(X[i : i + CHUNK], log_transform).sum(axis=0, dtype=np.float64)
        mean = total / len(X)
        for i in range(0, len(X), CHUNK):
            sq_dev += ((compress(X[i : i + CHUNK], log_transform) - mean) ** 2).sum(axis=0)
        std = np.sqrt(sq_dev / len(X))
        std[std < 1e-6] = 1.0  # constant features become 0
    return Scaler(mean.astype(np.float32), std.astype(np.float32), log_transform, clip, tuple(weeks))


def get_scaler(cfg: dict) -> Scaler:
    """Load the saved scaler, or fit a new one if it is missing or was made with other settings."""
    from data.dataset import load_split, processed_dir

    data = cfg["data"]
    path = processed_dir(cfg) / "scaler.npz"
    weeks = tuple(data["train_weeks"])
    wanted = (data["log_transform"], float(data["clip"]), weeks)
    if path.exists():
        scaler = Scaler.load(path)
        is_standardized = bool((scaler.std != 1).any())
        if (scaler.log_transform, scaler.clip, scaler.weeks) == wanted and is_standardized == data["standardize"]:
            return scaler
    print(f"Fitting the scaler on weeks {weeks[0]}-{weeks[1]}")
    scaler = fit_scaler(load_split(cfg, "train").X, weeks, data["log_transform"], data["standardize"], float(data["clip"]))
    scaler.save(path)
    return scaler


if __name__ == "__main__":
    from utils.config import load_config

    s = get_scaler(load_config())
    print(f"Scaler ready: {len(s.mean)} features, {(s.std == 1).sum()} constant, weeks {s.weeks[0]}-{s.weeks[1]}")
