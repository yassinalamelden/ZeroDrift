"""Load the YAML config and apply the seed in one call."""
from pathlib import Path

import yaml

from utils.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = REPO_ROOT / "configs" / "config.yaml", seed: bool = True) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if seed:
        set_seed(cfg.get("seed", 42), cfg.get("deterministic", True))
    return cfg


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Change settings from the command line, e.g. ["train.lr=0.0003", "model.dropout=0.1"]."""
    for item in overrides:
        name, _, text = item.partition("=")
        *parents, key = name.split(".")
        section = cfg
        for p in parents:
            section = section.get(p) if isinstance(section, dict) else None
        if not isinstance(section, dict) or key not in section or not text:
            raise ValueError(f"Cannot apply {item!r}: use an existing setting, like train.lr=0.0003")
        value = yaml.safe_load(text)
        if isinstance(section[key], float):
            value = float(value)  # YAML reads 3e-4 as text
        if type(value) is not type(section[key]):
            raise ValueError(f"{name} should be {type(section[key]).__name__}, got {text!r}")
        section[key] = value
    return cfg


if __name__ == "__main__":
    import json

    print(json.dumps(load_config(), indent=2))
