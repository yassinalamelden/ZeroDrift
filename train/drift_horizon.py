"""WP3: how do the models age over a year?

    python -m train.drift_horizon

Both models are trained on two 12-week windows (settings in config.yaml, drift_horizon):
    old     weeks 1-12, tested on weeks 17-64
    recent  weeks 37-48, tested on weeks 53-64
The windows have the same size, so on weeks 53-64 the gap between old and recent shows the effect of age,
not of having less data. Nothing is tuned here: both models use the settings of the main experiment.
"""
import argparse
import copy

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score

from data.dataset import Split, load_split, make_loader
from data.preprocess import Scaler, fit_scaler
from eval.evaluate import rates, threshold_at_fpr, tpr_at_fpr
from models.resmlp import build_model
from train import train_lgbm, train_zerodrift
from utils.config import REPO_ROOT, apply_overrides, load_config
from utils.progress import Stages
from utils.results import log_metrics
from utils.seed import set_seed

BLOCK = 12  # summarize the test weeks in blocks of this many weeks


def window_config(cfg: dict, window: dict) -> dict:
    """The config with the weeks of one window. Training, validation and test weeks must follow each other."""
    train, val, test = window["train_weeks"], window["val_weeks"], window["test_weeks"]
    if not train[0] <= train[1] < val[0] <= val[1] < test[0] <= test[1]:
        raise ValueError(f"Weeks must be in order and must not overlap: {window}")
    cfg = copy.deepcopy(cfg)
    cfg["data"].update(train_weeks=train, val_weeks=val, test_weeks=test)
    return cfg


def test_parts(cfg: dict) -> list[tuple[dict, str]]:
    """(config, split) pairs that cover the test weeks, which can span the train file (1-52) and the test file (53-64)."""
    first, last = cfg["data"]["test_weeks"]
    parts = []
    if first <= 52:
        early = copy.deepcopy(cfg)
        early["data"]["val_weeks"] = [first, min(last, 52)]  # "val" reads any weeks of the train file
        parts.append((early, "val"))
    if last >= 53:
        late = copy.deepcopy(cfg)
        late["data"]["test_weeks"] = [max(first, 53), last]
        parts.append((late, "test"))
    return parts


def window_scaler(cfg: dict) -> Scaler:
    """Fitted on this window only, and not saved, so the scaler of the main experiment stays in place."""
    d = cfg["data"]
    return fit_scaler(load_split(cfg, "train").X, d["train_weeks"], d["log_transform"], d["standardize"], float(d["clip"]))


def zerodrift_scores(cfg: dict, device: str) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Validation scores, test scores and the training history."""
    set_seed(cfg["seed"], cfg["deterministic"])
    scaler = window_scaler(cfg)
    loaders = train_zerodrift.get_loaders(cfg, device, scaler)
    model = build_model(cfg, in_dim=len(scaler.mean)).to(device)
    state, _, history = train_zerodrift.fit(cfg, model, *loaders, device)
    model.load_state_dict(state)
    val = train_zerodrift.predict(model, make_loader(cfg, "val", scaler), device)
    test = [train_zerodrift.predict(model, make_loader(c, split, scaler), device) for c, split in test_parts(cfg)]
    return val, np.concatenate(test), history


def lgbm_scores(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    model = train_lgbm.fit(cfg, *train_lgbm.prepare(cfg))
    test = [train_lgbm.predict(model, load_split(c, split).X) for c, split in test_parts(cfg)]
    return train_lgbm.predict(model, load_split(cfg, "val").X), np.concatenate(test)


def summarize(val: Split, val_scores: np.ndarray, y: np.ndarray, week: np.ndarray, scores: np.ndarray, fpr: float) -> tuple[list, list]:
    """One row per test week and one per block of weeks. The threshold comes from the validation weeks."""
    if not np.isfinite(scores).all():
        raise ValueError("NaN or infinite scores")
    threshold = threshold_at_fpr(val_scores[val.y == 0], fpr)
    weekly, blocks = [], []
    for w in np.unique(week):
        m = week == w
        weekly.append({"week": int(w), "tpr_at_1fpr": tpr_at_fpr(y[m], scores[m], 0.01), **rates(y[m], scores[m], threshold)})
    for first in range(int(week.min()), int(week.max()) + 1, BLOCK):
        last = min(first + BLOCK - 1, int(week.max()))
        m = (week >= first) & (week <= last)
        blocks.append({
            "test_weeks": f"{first}-{last}",
            "tpr_at_1fpr": tpr_at_fpr(y[m], scores[m], 0.01),
            "tpr_at_01fpr": tpr_at_fpr(y[m], scores[m], 0.001),
            "roc_auc": float(roc_auc_score(y[m], scores[m])),
            **rates(y[m], scores[m], threshold),
        })
    return weekly, blocks


def main() -> None:
    parser = argparse.ArgumentParser(description="Drift over a year: an old and a recent training window")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="change settings for this run")
    args = parser.parse_args()
    cfg = apply_overrides(load_config(), args.set)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    file_type, results = cfg["data"]["file_type"], REPO_ROOT / cfg["paths"]["results"]
    windows = {name: window_config(cfg, w) for name, w in cfg["drift_horizon"].items()}
    print(f"Drift over a year on {file_type} | {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'}")
    for name, c in windows.items():
        print(f"  {name}: " + ", ".join(f"{s} weeks {c['data'][f'{s}_weeks'][0]}-{c['data'][f'{s}_weeks'][1]}" for s in ("train", "val", "test")))

    stages = Stages([f"{model} {name}" for name in windows for model in ("ZeroDrift", "LightGBM")] + ["Save results"])
    runs, history_rows = {}, {}
    for name, c in windows.items():
        stages.next()
        val, test, history_rows[name] = zerodrift_scores(c, device)
        runs[name, "zerodrift"] = (val, test)
        stages.next()
        runs[name, "lgbm"] = lgbm_scores(c)

    stages.next()
    table = []
    for folder in ("weekly", "history"):
        (results / folder / file_type).mkdir(parents=True, exist_ok=True)
    for name, rows in history_rows.items():
        pl.DataFrame(rows).write_csv(results / "history" / file_type / f"horizon_{name}_zerodrift.csv")
    for (name, model), (val_scores, scores) in runs.items():
        c = windows[name]
        parts = [load_split(p, split) for p, split in test_parts(c)]
        y, week = np.concatenate([p.y for p in parts]), np.concatenate([p.meta["week"].to_numpy() for p in parts])
        weekly, blocks = summarize(load_split(c, "val"), val_scores, y, week, scores, cfg["eval"]["threshold_fpr"])
        run = f"horizon_{name}_{model}"
        pl.DataFrame(weekly).write_csv(results / "weekly" / file_type / f"{run}.csv")
        weeks = "{}-{}".format(*c["data"]["train_weeks"])
        for row in blocks:
            log_metrics(results / "drift_horizon.csv", run, row, file_type=file_type, train_weeks=weeks)
            table.append((run, weeks, row))
    stages.finish()

    print(f"\n{'run':28s}{'train':>8s}{'test':>8s}{'TPR@1%':>9s}{'TPR@0.1%':>10s}{'ROC-AUC':>9s}{'FPR':>8s}")
    for run, weeks, r in table:
        print(f"{run:28s}{weeks:>8s}{r['test_weeks']:>8s}{r['tpr_at_1fpr']:9.4f}{r['tpr_at_01fpr']:10.4f}{r['roc_auc']:9.4f}{r['fpr']:8.4f}")


if __name__ == "__main__":
    main()
