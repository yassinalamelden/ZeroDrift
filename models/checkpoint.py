"""Save and load a trained detector as one file: weights, settings, feature scaler and threshold."""
from pathlib import Path

import torch

from data.preprocess import Scaler
from models.resmlp import ZeroDrift, build_model
from utils.config import REPO_ROOT


def checkpoint_path(cfg: dict, run: str) -> Path:
    return REPO_ROOT / cfg["paths"]["checkpoints"] / cfg["data"]["file_type"] / f"{run}.pt"


def save_checkpoint(path: Path, state: dict, cfg: dict, scaler: Scaler, threshold: float, epoch: int) -> None:
    """The threshold is a logit: a file is flagged as malicious when its logit is above it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state": state,
        "cfg": cfg,
        "threshold": threshold,
        "epoch": epoch,
        "scaler": {"mean": torch.from_numpy(scaler.mean), "std": torch.from_numpy(scaler.std), "clip": scaler.clip,
                   "log_transform": scaler.log_transform, "weeks": list(scaler.weeks)},
    }, path)


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[ZeroDrift, Scaler, dict]:
    """Return the model in eval mode, its scaler, and the whole checkpoint (cfg, threshold, epoch)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    s = ckpt["scaler"]
    scaler = Scaler(s["mean"].numpy(), s["std"].numpy(), s["log_transform"], s["clip"], tuple(s["weeks"]))
    model = build_model(ckpt["cfg"], in_dim=len(scaler.mean))
    model.load_state_dict(ckpt["state"])
    return model.to(device).eval(), scaler, ckpt
