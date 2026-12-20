"""WP3: train the ZeroDrift encoder and classifier.

    python -m train.train_zerodrift --tune --run lr3 --set train.lr=0.0003   # validation only
    python -m train.train_zerodrift                                          # final run, evaluated on test

Choose settings with --tune. It never reads the test or challenge data, and logs to results/tuning.csv.
"""
import argparse
import copy
import time

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data.dataset import CachedLoader, load_split, make_loader
from data.preprocess import Scaler, get_scaler
from eval.evaluate import SPLITS, evaluate_run, save_scores, threshold_at_fpr, tpr_at_fpr
from models.checkpoint import checkpoint_path, save_checkpoint
from models.resmlp import ZeroDrift, build_model
from utils.config import REPO_ROOT, apply_overrides, load_config
from utils.progress import Stages, clock
from utils.results import log_metrics
from utils.seed import set_seed


def get_loaders(cfg: dict, device: str, scaler: Scaler) -> tuple:
    if device == "cuda" and cfg["train"]["cache_on_gpu"]:
        return tuple(CachedLoader(cfg, split, device, scaler) for split in ("train", "val"))
    return tuple(make_loader(cfg, split, scaler) for split in ("train", "val"))


@torch.no_grad()
def predict(model: ZeroDrift, loader, device: str, amp: bool = False) -> np.ndarray:
    """Logits for a whole split, in row order. Logits keep the ranking where probabilities would round to 1."""
    model.eval()
    out = []
    for x, _, _ in loader:
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            out.append(model(x.to(device))[0].float().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def fit(cfg: dict, model: ZeroDrift, train_loader, val_loader, device: str) -> tuple[dict, dict, list[dict]]:
    """Train with early stopping. Return the weights and metrics of the best epoch, and the history."""
    t = cfg["train"]
    amp = t["amp"] and device == "cuda"
    y_train, y_val = load_split(cfg, "train").y, load_split(cfg, "val").y
    weight = (y_train == 0).sum() / (y_train == 1).sum() if t["class_weights"] == "auto" else 1.0
    pos_weight = torch.tensor(float(weight), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"] * len(train_loader))
    grad_scaler = torch.amp.GradScaler(device, enabled=amp)

    best, best_score, best_state, history = {}, -1.0, {}, []
    patience = t["early_stopping"]["patience"]
    with tqdm(total=t["epochs"] * len(train_loader), desc="training", unit="batch", dynamic_ncols=True) as bar:
        for epoch in range(1, t["epochs"] + 1):
            start, total = time.time(), torch.zeros((), device=device)
            model.train()
            for x, y, _ in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device, dtype=torch.float16, enabled=amp):
                    loss = F.binary_cross_entropy_with_logits(model(x)[0], y, pos_weight=pos_weight)
                opt.zero_grad(set_to_none=True)
                grad_scaler.scale(loss).backward()
                grad_scaler.step(opt)
                grad_scaler.update()
                schedule.step()
                total += loss.detach()
                bar.update()
            train_loss = total.item() / len(train_loader)
            if not np.isfinite(train_loss):
                raise RuntimeError(f"Training diverged in epoch {epoch}. Try a lower train.lr")

            logits = predict(model, val_loader, device, amp)
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": float(np.mean(np.logaddexp(0, logits) - y_val * logits)),
                "val_tpr_at_1fpr": tpr_at_fpr(y_val, logits, 0.01),
                "val_tpr_at_01fpr": tpr_at_fpr(y_val, logits, 0.001),
            }
            history.append(row)
            # The average of both TPRs: at 1% FPR alone, overconfident late epochs that fail at 0.1% can win.
            score = (row["val_tpr_at_1fpr"] + row["val_tpr_at_01fpr"]) / 2
            improved = score > best_score
            if improved:
                best, best_score, best_state = row, score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            waited = epoch - best["epoch"]
            bar.set_postfix(epoch=f"{epoch}/{t['epochs']}", best=f"{best_score:.4f}")
            bar.write(
                f"epoch {epoch:2d}/{t['epochs']}  loss {train_loss:.4f}  val loss {row['val_loss']:.4f}  "
                f"TPR@1% {row['val_tpr_at_1fpr']:.4f}  TPR@0.1% {row['val_tpr_at_01fpr']:.4f}  avg {score:.4f}  {clock(time.time() - start)}  "
                + ("new best" if improved else f"no gain for {waited}/{patience}")
            )
            if waited >= patience:
                bar.write(f"Stopped early: no better epoch since {best['epoch']}")
                break
    return best_state, best, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ZeroDrift")
    parser.add_argument("--run", default="zerodrift", help="name used for the checkpoint and result files")
    parser.add_argument("--tune", action="store_true", help="validation only: no test or challenge scores")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="change settings for this run")
    args = parser.parse_args()

    cfg = apply_overrides(load_config(), args.set)
    set_seed(cfg["seed"], cfg["deterministic"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    file_type, results = cfg["data"]["file_type"], REPO_ROOT / cfg["paths"]["results"]
    settings = " ".join(args.set) or "config defaults"
    print(f"ZeroDrift on {file_type} | run {args.run} | {settings} | {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'}")

    stages = Stages(["Load data", "Train", "Save model"] + ([] if args.tune else ["Score all splits", "Evaluate"]))
    stages.next()
    scaler = get_scaler(cfg)
    train_loader, val_loader = get_loaders(cfg, device, scaler)

    stages.next()
    model = build_model(cfg, in_dim=len(scaler.mean)).to(device)
    best_state, best, history = fit(cfg, model, train_loader, val_loader, device)
    model.load_state_dict(best_state)
    del train_loader  # frees the GPU cache

    stages.next()
    val = load_split(cfg, "val")
    val_logits = predict(model, make_loader(cfg, "val", scaler), device)
    threshold = threshold_at_fpr(val_logits[val.y == 0], cfg["eval"]["threshold_fpr"])
    path = checkpoint_path(cfg, args.run)
    save_checkpoint(path, best_state, copy.deepcopy(cfg), scaler, threshold, best["epoch"])
    history_path = results / "history" / file_type / f"{args.run}.csv"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(history).write_csv(history_path)
    print(f"      best epoch {best['epoch']} of {len(history)}, saved to {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}")

    if args.tune:
        log_metrics(results / "tuning.csv", args.run, best, file_type=file_type, settings=settings)
        stages.finish()
        summary = best
    else:
        stages.next()
        scores = {s: val_logits if s == "val" else predict(model, make_loader(cfg, s, scaler), device) for s in SPLITS}
        save_scores(cfg, args.run, scores)
        stages.next()
        summary = evaluate_run(cfg, args.run, "zerodrift")
        stages.finish()
    print(f"\nResults for {args.run}")
    for name, value in summary.items():
        print(f"  {name:36s}{value:.4f}" if isinstance(value, float) else f"  {name:36s}{value}")


if __name__ == "__main__":
    main()
