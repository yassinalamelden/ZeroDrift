"""Issue #15: score uploaded Wi-Fi frames with the trained Wi-Fi model (train/train_wifi.py, checkpoints/wifi/).

The /logs page reads a Wireshark CSV of 802.11 frames. When its columns match the WPA3 Attacks Dataset's, this module
runs the residual MLP on every frame: the score is 1 - P(normal), as in training, and a frame is flagged when its score
is over the threshold saved with the model (1% false alarms on the validation frames). The predicted attack is the
attack class with the highest probability.

Limits: the model was trained on one lab network (one access point, four stations), so on other networks its scores
are untested. Frames are scored one by one; the model never sees addresses, names or times (they are not features).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch

from models.wifi_mlp import WifiMLP

BATCH = 8192


class WifiScorer:
    def __init__(self, path: Path):
        # our own checkpoint (written by train/train_wifi.py): it holds the fitted featurizer as a Python object
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.path = path
        self.classes: list[str] = ck["classes"]
        self.featurizer = ck["featurizer"]
        self.threshold = float(ck["threshold"])
        self.model = WifiMLP(len(ck["features"]), len(self.classes), ck["block_dims"], ck["dropout"])
        self.model.load_state_dict(ck["state"])
        self.model.eval()

    @classmethod
    def load(cls, cfg: dict, root: Path) -> "WifiScorer | None":
        """The model named in wifi.viewer.model, or None (with a note) when it has not been trained."""
        path = Path(cfg["wifi"]["viewer"]["model"])
        path = path if path.is_absolute() else root / path
        if not path.exists():
            print(f"No Wi-Fi model at {path}: Wi-Fi uploads are shown without scores (train it: python -m train.train_wifi)")
            return None
        return cls(path)

    def columns(self) -> list[str]:
        """The CSV columns the model reads."""
        f = self.featurizer
        return list(dict.fromkeys([*f.numeric, *f.flags, *f.categories]))

    def coverage(self, header: list[str]) -> float:
        need = self.columns()
        return sum(c in header for c in need) / len(need)

    @torch.no_grad()
    def score(self, df: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
        """Per frame: the attack score (1 - P(normal)) and the most likely attack."""
        X = self.featurizer.transform(df)
        scores, best = [], []
        for i in range(0, len(X), BATCH):
            p = torch.softmax(self.model(torch.from_numpy(X[i:i + BATCH])).float(), dim=-1)
            scores.append((1 - p[:, 0]).numpy())
            best.append(p[:, 1:].argmax(dim=-1).numpy() + 1)
        if not scores:
            return np.zeros(0, np.float32), []
        names = np.array(self.classes, dtype=object)[np.concatenate(best)]
        return np.concatenate(scores), names.tolist()
