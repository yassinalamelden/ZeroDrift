"""Block and sampling rules for the test-then-update stream."""
from math import ceil

import numpy as np

from eval.evaluate import threshold_at_fpr


def make_blocks(first: int, last: int, size: int) -> list[tuple[int, int]]:
    """Split inclusive weeks without crossing the week 52 file boundary."""
    if size <= 0 or last < first or (last - first + 1) % size:
        raise ValueError("Weeks must split into complete blocks")
    blocks = [(week, week + size - 1) for week in range(first, last + 1, size)]
    if any(start <= 52 < end for start, end in blocks):
        raise ValueError("Block crosses the file boundary")
    return blocks


def draw_slices(n: int, calibration_share: float, train_share: float, rule: str,
                seed: int, block: int, logits: np.ndarray | None = None,
                threshold: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Reserve calibration rows before selecting training rows from the remainder."""
    rows = np.arange(n, dtype=np.int64)
    rng = np.random.default_rng([seed, block, 0])
    calibration = np.sort(rng.choice(rows, ceil(calibration_share * n), replace=False))
    rest = np.setdiff1d(rows, calibration, assume_unique=True)
    count = min(ceil(train_share * n), len(rest))
    if rule == "none":
        training = rest[:0]
    elif rule == "all":
        training = rest
    elif rule == "random":
        rng = np.random.default_rng([seed, block, 1])
        training = rng.choice(rest, count, replace=False)
    elif rule == "uncertainty":
        if logits is None or threshold is None:
            raise ValueError("Uncertainty sampling requires logits and a threshold")
        order = np.argsort(np.abs(logits[rest] - threshold), kind="stable")
        training = rest[order[:count]]
    else:
        raise ValueError(f"Unknown training rule: {rule}")
    return calibration, np.sort(training)


def arrived_blocks(k: int, delay: int) -> list[int]:
    """Return block indices whose labels have arrived."""
    return list(range(k - delay + 1))


def recalibrate(benign_scores: np.ndarray, current: float, fpr: float, min_benign: int) -> float:
    """Keep the current threshold until enough benign scores have arrived."""
    if len(benign_scores) < min_benign:
        return current
    return threshold_at_fpr(benign_scores, fpr)
