"""WP2: LightGBM baselines, the numbers the neural model has to beat.

    python -m train.train_lgbm              # train on weeks 1-48, then evaluate
    python -m train.train_lgbm --rounds 10  # quick timing check: nothing is saved
    python -m train.train_lgbm --official   # evaluate the published EMBER2024 model, no training
    python -m train.train_lgbm --set data.file_type=Win64   # any of these on the Win64 files

Trees do not need scaled inputs, so both use the raw features.
"""
import argparse
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
from tqdm import tqdm

from data.dataset import load_split
from eval.evaluate import SPLITS, evaluate_run, save_scores
from utils.config import REPO_ROOT, apply_overrides, load_config
from utils.progress import Stages

OFFICIAL_REPO = "joyce8/EMBER2024-benchmark-models"
# Feature columns that hold codes instead of amounts. Same list as the official training code.
CATEGORICAL = [2, 3, 4, 5, 6, 701, 702]


def lgbm_params(cfg: dict) -> dict:
    return dict(cfg["lgbm"]["params"], seed=cfg["seed"], deterministic=True, force_col_wise=True)


def prepare(cfg: dict) -> tuple[lgb.Dataset, lgb.Dataset]:
    """Build LightGBM's compressed copy of the training and validation weeks."""
    tr, va = load_split(cfg, "train"), load_split(cfg, "val")
    options = {"categorical_feature": CATEGORICAL, "params": lgbm_params(cfg)}
    train_set = lgb.Dataset(tr.X, tr.y, **options).construct()
    return train_set, lgb.Dataset(va.X, va.y, reference=train_set, **options).construct()


def fit(cfg: dict, train_set: lgb.Dataset, val_set: lgb.Dataset, rounds: int | None = None,
        leave: bool = True) -> lgb.Booster:
    """Train with a live progress bar (leave=False erases it when done). The validation weeks are only monitored, as in the official setup."""
    rounds = rounds or cfg["lgbm"]["rounds"]
    with tqdm(total=rounds, desc="training", unit="round", dynamic_ncols=True, leave=leave) as bar:

        def update(env) -> None:
            bar.set_postfix({f"val_{name}": f"{value:.4f}" for _, name, value, *_ in env.evaluation_result_list}, refresh=False)
            bar.update()

        return lgb.train(lgbm_params(cfg), train_set, rounds, valid_sets=[val_set], valid_names=["val"], callbacks=[update])


def load_official(cfg: dict) -> lgb.Booster:
    """Download the published model for this file type. It was trained on weeks 1-52."""
    folder = REPO_ROOT / cfg["paths"]["lgbm_models"]
    os.environ.setdefault("HF_HOME", str(folder / ".hf"))  # keep caches inside the project
    from huggingface_hub import hf_hub_download

    name = f"EMBER2024_{cfg['data']['file_type']}.model"
    return lgb.Booster(model_file=hf_hub_download(OFFICIAL_REPO, name, revision=cfg["lgbm"]["hf_revision"], local_dir=folder))


def predict(model: lgb.Booster, X: np.ndarray, chunk: int = 10_000, desc: str | None = None) -> np.ndarray:
    starts = tqdm(range(0, len(X), chunk), desc=desc, unit="chunk", disable=desc is None, dynamic_ncols=True)
    return np.concatenate([model.predict(X[i : i + chunk]) for i in starts])


def score(cfg: dict, model: lgb.Booster, run: str) -> None:
    save_scores(cfg, run, {split: predict(model, load_split(cfg, split).X, desc=f"scoring {split}") for split in SPLITS})


def model_path(cfg: dict) -> Path:
    return REPO_ROOT / cfg["paths"]["checkpoints"] / cfg["data"]["file_type"] / "lgbm.model"


def main() -> None:
    parser = argparse.ArgumentParser(description="LightGBM baselines")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--official", action="store_true", help="evaluate the published model instead of training")
    group.add_argument("--rounds", type=int, help="train only this many rounds to check the speed; saves nothing")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="change settings for this run")
    args = parser.parse_args()
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be at least 1")

    cfg = apply_overrides(load_config(), args.set)
    print(f"LightGBM on {cfg['data']['file_type']}")
    if args.rounds:
        stages = Stages(["Prepare data", "Train"])
        stages.next()
        sets = prepare(cfg)
        stages.next()
        fit(cfg, *sets, args.rounds)
        stages.finish()
        return

    if args.official:
        run, stages = "lgbm_official", Stages(["Load official model", "Score all splits", "Evaluate"])
        stages.next()
        model = load_official(cfg)
    else:
        run, stages = "lgbm", Stages(["Prepare data", "Train", "Save model", "Score all splits", "Evaluate"])
        stages.next()
        sets = prepare(cfg)
        stages.next()
        model = fit(cfg, *sets)
        stages.next()
        path = model_path(cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(path)
        print(f"      {path.relative_to(REPO_ROOT)}")
    stages.next()
    score(cfg, model, run)
    stages.next()
    summary = evaluate_run(cfg, run, "baselines")
    stages.finish()
    print(f"\nResults for {run}")
    for name, value in summary.items():
        print(f"  {name:36s}{value:.4f}")


if __name__ == "__main__":
    main()
