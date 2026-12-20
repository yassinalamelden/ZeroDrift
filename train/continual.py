"""WP4: score each block before adapting the old-window detector."""
import argparse
import csv
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

import lightgbm as lgb
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F
from tqdm import tqdm

from data.dataset import Split, load_split, make_loader
from data.preprocess import Scaler
from eval.continual_stats import wilson_interval
from eval.evaluate import rates, threshold_at_fpr, tpr_at_fpr
from models.checkpoint import checkpoint_path, load_checkpoint, save_checkpoint
from models.resmlp import ZeroDrift, build_model
from train import train_lgbm, train_zerodrift
from train.continual_stream import arrived_blocks, draw_slices, make_blocks, recalibrate
from train.drift_horizon import test_parts, window_config, window_scaler
from utils.config import REPO_ROOT, apply_overrides, load_config
from utils.progress import clock
from utils.results import log_rows
from utils.seed import set_seed


@dataclass(frozen=True)
class RunSpec:
    name: str
    model: str
    rule: str
    updates: bool
    recalibrate: bool
    delay: int = 0
    shuffle_labels: bool = False


RUNS: dict[str, RunSpec] = {run.name: run for run in (
    RunSpec("frozen", "zerodrift", "none", False, False),
    RunSpec("threshold_only", "zerodrift", "none", False, True),
    RunSpec("random", "zerodrift", "random", True, True),
    RunSpec("uncertainty", "zerodrift", "uncertainty", True, True),
    RunSpec("all_labels", "zerodrift", "all", True, True),
    RunSpec("random_delay1", "zerodrift", "random", True, True, delay=1),
    RunSpec("uncertainty_delay1", "zerodrift", "uncertainty", True, True, delay=1),
    RunSpec("shuffled_labels", "zerodrift", "random", True, True, shuffle_labels=True),
    RunSpec("lgbm_random", "lgbm", "random", True, True),
)}


def run_shares(cfg: dict, spec: RunSpec) -> list[float]:
    """Training budgets for this study arm, excluding calibration."""
    c = cfg["continual"]
    if spec.name in ("random", "uncertainty"):
        return list(c["train_shares"])
    if spec.rule == "all":
        return [1 - c["calibration_share"]]
    return [0.0] if spec.rule == "none" else [c["main_share"]]


def start_config(cfg: dict) -> dict:
    """Use the training and validation weeks of the configured start window."""
    return window_config(cfg, cfg["drift_horizon"][cfg["continual"]["start"]])


@dataclass
class Stream:
    blocks: list[tuple[int, int]]
    splits: list[Split]


def load_stream(cfg: dict) -> Stream:
    """Open each block from its source file, keeping raw features on disk."""
    c = cfg["continual"]
    blocks = make_blocks(*c["stream_weeks"], c["block_weeks"])
    splits = []
    for block in blocks:
        window = {**cfg, "data": {**cfg["data"], "test_weeks": block}}
        (part, split), = test_parts(window)
        splits.append(load_split(part, split))
    return Stream(blocks, splits)


def load_start_model(cfg: dict, device: str) -> tuple[ZeroDrift, Scaler, float]:
    """Restore or train the old detector, then measure its validation threshold."""
    cfg = start_config(cfg)
    path = checkpoint_path(cfg, "old_window")
    missing = not path.is_file()
    if missing:
        set_seed(cfg["seed"], cfg["deterministic"])
        scaler = window_scaler(cfg)
        model = build_model(cfg, len(scaler.mean)).to(device)
        loaders = train_zerodrift.get_loaders(cfg, device, scaler)
        state, best, _ = train_zerodrift.fit(cfg, model, *loaders, device)
        model.load_state_dict(state)
        del loaders
    else:
        model, scaler, _ = load_checkpoint(path, device)
    scores = train_zerodrift.predict(model, make_loader(cfg, "val", scaler), device)
    benign = load_split(cfg, "val").y == 0
    threshold = threshold_at_fpr(scores[benign], 0.01)
    if missing:
        save_checkpoint(path, state, cfg, scaler, threshold, best["epoch"])
    return model.eval(), scaler, threshold


def predict_array(model: ZeroDrift, X_scaled: np.ndarray, device: str, batch: int = 4096) -> np.ndarray:
    """Predict float64 logits from scaled features in their original order."""
    if not len(X_scaled):
        return np.empty(0, dtype=np.float64)
    batches = ((torch.from_numpy(X_scaled[i:i + batch]), None, None) for i in range(0, len(X_scaled), batch))
    return train_zerodrift.predict(model, batches, device)


class Learner(Protocol):
    def score(self, X_raw: np.ndarray) -> np.ndarray: ...
    def update(self, X_raw: np.ndarray, y: np.ndarray, seed: int, block: int) -> None: ...


class ZeroDriftLearner(Learner):
    """Fine-tune the same encoder over time with a fixed input scaler."""

    def __init__(self, cfg: dict, model: ZeroDrift, scaler: Scaler, device: str, replay: Split | None):
        self.cfg, self.model, self.scaler = cfg, model, scaler
        self.device, self.replay = device, replay

    def score(self, X_raw: np.ndarray) -> np.ndarray:
        """Scale on demand to bound temporary memory."""
        out = np.empty(len(X_raw), dtype=np.float64)
        for i in range(0, len(out), 4096):
            batch = slice(i, i + 4096)
            out[batch] = predict_array(self.model, self.scaler.transform(X_raw[batch]), self.device)
        return out

    def update(self, X_raw: np.ndarray, y: np.ndarray, seed: int, block: int) -> None:
        """Fit on the arrived pool and a reproducible sample from the start window."""
        c, train = self.cfg["continual"], self.cfg["train"]
        if not len(y):
            return
        if self.replay is not None and c["replay"]:
            count = min(len(y), len(self.replay.y))
            rows = np.random.default_rng([seed, block, 2]).choice(len(self.replay.y), count, replace=False)
            X_raw = np.concatenate((X_raw, self.replay.X[rows]))
            y = np.concatenate((y, self.replay.y[rows]))
        positives = np.count_nonzero(y)
        weight = 1.0
        if train["class_weights"] == "auto" and 0 < positives < len(y):
            weight = (len(y) - positives) / positives
        pos_weight = torch.tensor(float(weight), device=self.device)
        set_seed(seed, self.cfg["deterministic"])
        rng = np.random.default_rng([seed, block, 4])
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=c["finetune_lr"], weight_decay=train["weight_decay"])
        amp = self.device == "cuda" and train["amp"]
        grad = torch.amp.GradScaler(self.device, enabled=amp)
        batch = c["finetune_batch_size"]
        self.model.train()
        steps = c["finetune_epochs"] * -(-len(y) // batch)
        bar = tqdm(total=steps, desc="fine-tune", unit="batch", leave=False, dynamic_ncols=True)
        for _ in range(c["finetune_epochs"]):
            order = rng.permutation(len(y))
            for start in range(0, len(y), batch):
                rows = order[start:start + batch]
                # A final singleton uses the existing BatchNorm running statistics.
                self.model.train(len(rows) > 1)
                x = torch.from_numpy(self.scaler.transform(X_raw[rows])).to(self.device)
                target = torch.from_numpy(y[rows].astype(np.float32)).to(self.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device, dtype=torch.float16, enabled=amp):
                    loss = F.binary_cross_entropy_with_logits(self.model(x)[0], target, pos_weight=pos_weight)
                grad.scale(loss).backward()
                grad.step(optimizer)
                grad.update()
                bar.set_postfix(loss=f"{loss.item():.4f}", refresh=False)
                bar.update()
        bar.close()
        self.model.eval()


def block_row(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Summarize ranking and fixed-threshold decisions on one set of scores."""
    benign = scores[y == 0]
    low, high = wilson_interval(int(np.sum(benign > threshold)), len(benign))
    return {"tpr_at_1fpr": tpr_at_fpr(y, scores, 0.01), "tpr_at_01fpr": tpr_at_fpr(y, scores, 0.001),
            "roc_auc": float(roc_auc_score(y, scores)), "threshold": threshold,
            **rates(y, scores, threshold), "fpr_low": low, "fpr_high": high}


def week_rows(y: np.ndarray, week: np.ndarray, scores: np.ndarray, threshold: float) -> list[dict]:
    """Apply the scoring-time threshold separately to each calendar week."""
    rows = []
    for w in np.unique(week):
        mask = week == w
        rows.append({"week": int(w), **block_row(y[mask], scores[mask], threshold)})
    return rows


def _gather(stream, slices, blocks):
    """Copy selected raw rows and labels in block order, one block at a time."""
    count = sum(len(slices[b]) for b in blocks)
    first = stream.splits[blocks[0]]
    X = np.empty((count, first.X.shape[1]), dtype=first.X.dtype)
    y = np.empty(count, dtype=first.y.dtype)
    start = 0
    for b in blocks:
        rows = slices[b]
        end = start + len(rows)
        X[start:end], y[start:end] = stream.splits[b].X[rows], stream.splits[b].y[rows]
        start = end
    return X, y


def _update(cfg, spec, stream, learner, seed, k, training, calibration, threshold, trace):
    """Use only arrived labels and recalibrate with scores from the updated learner."""
    arrived = arrived_blocks(k, spec.delay)
    if not arrived:
        return threshold
    recent = arrived[-cfg["threshold_blocks"]:]
    if spec.updates:
        X, y = _gather(stream, training, arrived)
        if spec.shuffle_labels:
            y = np.random.default_rng([seed, k, 3]).permutation(y)
        learner.update(X, y, seed, k)
        if trace is not None:
            trace.append({"event": "update", "block": k,
                          "pool": {(b, i) for b in arrived for i in training[b]},
                          "calibration_slice": {(b, i) for b in arrived for i in calibration[b]},
                          "calibration": {(b, i) for b in recent for i in calibration[b]
                                          if spec.recalibrate and stream.splits[b].y[i] == 0}})
    if spec.recalibrate:
        X, y = _gather(stream, calibration, recent)
        return recalibrate(learner.score(X[y == 0]), threshold, 0.01, cfg["min_benign"])
    return threshold


def run_stream(cfg: dict, spec: RunSpec, share: float, seed: int, stream: Stream, learner: Learner,
               threshold: float, trace: list | None = None) -> tuple[list[dict], list[dict]]:
    """Score, reserve labels, report metrics, then adapt for the next block."""
    c = cfg["continual"]
    blocks, weekly, training, calibration = [], [], [], []
    labels_used = 0
    for k, ((first, last), split) in enumerate(zip(stream.blocks, stream.splits, strict=True)):
        scores = learner.score(split.X)
        if trace is not None:
            trace.append({"event": "score", "block": k})
        if spec.updates or spec.recalibrate:
            cal, train = draw_slices(len(scores), c["calibration_share"], share, spec.rule, seed, k, scores, threshold)
            calibration.append(cal)
            training.append(train)
            labels_used += len(cal) + len(train)
        meta = dict(run=spec.name, share=share, delay=spec.delay, seed=seed, block=f"{first}-{last}",
                    labels_used=labels_used)
        row = block_row(split.y, scores, threshold)
        blocks.append({**meta, **row})
        print(f"  block {first}-{last}  TPR@1%FPR {row['tpr_at_1fpr']:.1%}  FPR {row['fpr']:.2%}  "
              f"thr {threshold:.3f}  labels {labels_used:,}", flush=True)
        weekly.extend({**meta, **r} for r in week_rows(split.y, split.meta["week"].to_numpy(), scores, threshold))
        if spec.updates or spec.recalibrate:
            begin = time.time()
            threshold = _update(c, spec, stream, learner, seed, k, training, calibration, threshold, trace)
            print(f"    update {time.time() - begin:.0f}s", flush=True)
    return blocks, weekly


class LgbmLearner(Learner):
    """Refit the tree baseline on the start window and all arrived training rows."""

    def __init__(self, cfg: dict, base: Split, val: Split):
        self.cfg, self.base, self.val = cfg, base, val
        self.model = self._fit(base.X, base.y, cfg["seed"])

    def _fit(self, X: np.ndarray, y: np.ndarray, seed: int) -> lgb.Booster:
        """Bin validation against the fresh training set and monitor it during fitting."""
        cfg = {**self.cfg, "seed": seed}
        options = {"categorical_feature": train_lgbm.CATEGORICAL, "params": train_lgbm.lgbm_params(cfg)}
        train = lgb.Dataset(X, y, **options).construct()
        val = lgb.Dataset(self.val.X, self.val.y, reference=train, **options).construct()
        return train_lgbm.fit(cfg, train, val, leave=False)

    def score(self, X_raw: np.ndarray) -> np.ndarray:
        """Predict on raw features, including an empty benign calibration slice."""
        if not len(X_raw):
            return np.empty(0, dtype=np.float64)
        return train_lgbm.predict(self.model, X_raw)

    def update(self, X_raw: np.ndarray, y: np.ndarray, seed: int, block: int) -> None:
        """Replace the booster with a fresh fit on the base plus the current pool."""
        X = np.concatenate((self.base.X, X_raw))
        labels = np.concatenate((self.base.y, y))
        self.model = self._fit(X, labels, seed)


def check_frozen(cfg: dict, week_rows: list[dict]) -> int:
    """Count the largest weekly disagreement with the old-window horizon experiment."""
    path = REPO_ROOT / cfg["paths"]["results"] / "weekly" / cfg["data"]["file_type"] / "horizon_old_zerodrift.csv"
    with path.open(newline="") as f:
        reference = {int(row["week"]): row for row in csv.DictReader(f)}
    observed = {row["week"]: row for row in week_rows if row["run"] == "frozen"}
    largest = 0
    for split in load_stream(cfg).splits:
        weeks = split.meta["week"].to_numpy()
        for week in np.unique(weeks):
            labels = split.y[weeks == week]
            malware = int(np.count_nonzero(labels))
            for metric, count in (("tpr_at_1fpr", malware), ("fpr", len(labels) - malware)):
                gap = abs(observed[week][metric] - float(reference[week][metric]))
                largest = max(largest, round(gap * count))
    return largest


def _combinations(cfg, args):
    """Yield each selected arm with its eligible training shares and seeds."""
    seeds = args.seeds or cfg["continual"]["seeds"]
    for name in args.runs:
        spec = RUNS[name]
        selected_seeds = seeds[:1] if name in ("frozen", "lgbm_random") else seeds
        for share in run_shares(cfg, spec):
            if args.shares is None or share in args.shares:
                for seed in selected_seeds:
                    yield spec, share, seed


def main() -> None:
    """Run selected study arms and append block and weekly metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    parser.add_argument("--shares", nargs="+", type=float)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    cfg = apply_overrides(load_config(), args.set)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stream = load_stream(cfg)
    start = start_config(cfg)
    base = load_split(start, "train")
    results_dir = REPO_ROOT / cfg["paths"]["results"]
    metadata = {"file_type": cfg["data"]["file_type"], "started": started}
    neural_start = None
    combos = list(_combinations(cfg, args))
    print(f"Device: {device} | {len(combos)} combinations (run share seed): "
          + ", ".join(f"{spec.name} {share:g} {seed}" for spec, share, seed in combos), flush=True)
    begin = time.time()
    for number, (spec, share, seed) in enumerate(combos, 1):
        print(f"\n[{number}/{len(combos)}] {spec.name}  share {share:.1%}  seed {seed}", flush=True)
        combo_begin = time.time()
        if spec.model == "lgbm":
            val = load_split(start, "val")
            learner = LgbmLearner(cfg, base, val)
            threshold = threshold_at_fpr(learner.score(val.X)[val.y == 0], 0.01)
        else:
            if neural_start is None:
                neural_start = load_start_model(cfg, device)
            model, scaler, threshold = neural_start
            learner = ZeroDriftLearner(cfg, deepcopy(model), scaler, device, base)
        blocks, weekly = run_stream(cfg, spec, share, seed, stream, learner, threshold)
        if spec.name == "frozen" and list(cfg["continual"]["stream_weeks"]) == [17, 64]:
            gap = check_frozen(cfg, weekly)
            print(f"check_frozen: largest gap = {gap} files")
            if gap > 2:
                raise SystemExit("Frozen gap exceeds 2 files")
        log_rows(results_dir / "continual_weekly.csv", weekly, **metadata)
        log_rows(results_dir / "continual.csv", blocks, **metadata)
        after = [r for r in weekly if r["week"] >= 33]
        if after:
            print(f"  weeks 33-64 mean: TPR@1%FPR {np.mean([r['tpr_at_1fpr'] for r in after]):.1%}  "
                  f"FPR {np.mean([r['fpr'] for r in after]):.2%}", flush=True)
        elapsed = time.time() - begin
        left = (elapsed / number) * (len(combos) - number)
        print(f"  done in {clock(time.time() - combo_begin)} | elapsed {clock(elapsed)} | ETA {clock(left)}", flush=True)
    print(f"\nRows written to {results_dir / 'continual.csv'} and {results_dir / 'continual_weekly.csv'}")
    print("Next: python -m eval.continual_stats")


if __name__ == "__main__":
    main()
