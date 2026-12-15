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


if __name__ == "__main__":
    import json

    print(json.dumps(load_config(), indent=2))
