"""Issue #15 part 1: Wi-Fi attack detection on the WPA3 Attacks Dataset, LightGBM and a residual MLP.

    python -m train.train_wifi --smoke            # a quick check on a few thousand frames; saves nothing
    python -m train.train_wifi                    # both models; writes results/wifi.csv and results/wifi_classes.csv
    python -m train.train_wifi --unseen           # also leave each attack out of training (results/wifi_unseen.csv)
    python -m train.train_wifi --unseen --skip-main   # only the leave-one-attack-out runs (settings: wifi.unseen)
    python -m train.train_wifi --tune             # LightGBM settings on validation only (results/wifi_tuning.csv)
    python -m train.train_wifi --drift-check      # can normal frames from the training period be told from test ones?
    python -m train.train_wifi --no-radio         # without signal strength and channel fields (runs named *_noradio)
    python -m train.train_wifi --models lgbm --set wifi.lgbm.rounds=100

Both models are multiclass (normal plus each attack). For the attack-vs-normal numbers the score of a frame is
1 - P(normal), and the decision threshold is the one that gives 1% false alarms on the validation frames.
Checkpoints go to checkpoints/wifi/ (git-ignored). Dataset credit: Halbouni, Ong and Leow, Mendeley Data,
doi:10.17632/cxx5t5nw7z.3, CC BY 4.0.
"""
from __future__ import annotations

import argparse
import copy
import itertools

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score, roc_auc_score

from data.wifi import WifiData, build, load_frames
from eval.evaluate import rates, threshold_at_fpr, tpr_at_fpr
from models.wifi_mlp import WifiMLP, attack_score
from utils.config import REPO_ROOT, apply_overrides, load_config
from utils.progress import Stages
from utils.results import log_metrics, log_rows
from utils.seed import set_seed

MODELS = ("lgbm", "mlp")


# ---------------------------------------------------------------- the two models

def fit_lgbm(cfg: dict, data: WifiData):
    import lightgbm as lgb

    w = cfg["wifi"]["lgbm"]
    params = dict(w["params"], num_class=len(data.classes), seed=cfg["seed"], deterministic=True, force_col_wise=True)
    train = lgb.Dataset(data.X["train"], data.y["train"], params=params).construct()
    val = lgb.Dataset(data.X["val"], data.y["val"], reference=train, params=params).construct()

    def macro_f1(preds, dataset):  # stop on what we report, like the MLP; the validation loss rises too early
        pred = preds.reshape(len(data.classes), -1).argmax(0) if preds.ndim == 1 else preds.argmax(1)
        return "macro_f1", f1_score(dataset.get_label(), pred, average="macro", zero_division=0), True

    model = lgb.train(dict(params, metric="None"), train, w["rounds"], valid_sets=[val], valid_names=["val"],
                      feval=macro_f1, callbacks=[lgb.early_stopping(w["patience"], verbose=False),
                                                 lgb.log_evaluation(25)])
    print(f"      best round {model.best_iteration} of {w['rounds']}", flush=True)
    return model, lambda X: model.predict(X, num_iteration=model.best_iteration)


def fit_mlp(cfg: dict, data: WifiData, device: str):
    m = cfg["wifi"]["mlp"]
    set_seed(cfg["seed"], cfg.get("deterministic", True))
    model = WifiMLP(data.X["train"].shape[1], len(data.classes), m["block_dims"], m["dropout"]).to(device)
    counts = np.bincount(data.y["train"], minlength=len(data.classes)).astype(np.float64)
    power = {"balanced": 1.0, "sqrt": 0.5, "none": 0.0}[m["class_weights"]]  # sqrt: rare attacks count more, not fully
    weights = np.where(counts > 0, (counts.max() / np.maximum(counts, 1)) ** power, 0.0)
    weights = weights / weights[counts > 0].mean()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=m["lr"], weight_decay=m["weight_decay"])
    X = torch.from_numpy(data.X["train"]).to(device)
    y = torch.tensor(data.y["train"]).to(device)  # a copy: Polars arrays can be read-only
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])

    def probs(Xn: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(Xn), 8192):
                out.append(torch.softmax(model(torch.from_numpy(Xn[i:i + 8192]).to(device)).float(), -1).cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, len(data.classes)))

    best, best_state, wait = -1.0, None, 0
    for epoch in range(1, m["epochs"] + 1):
        model.train()
        order = torch.randperm(len(X), generator=gen).to(device)
        for i in range(0, len(X), m["batch_size"]):
            idx = order[i:i + m["batch_size"]]
            if len(idx) < 2:
                continue  # BatchNorm needs two rows
            loss = loss_fn(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        f1 = f1_score(data.y["val"], probs(data.X["val"]).argmax(1), average="macro", zero_division=0)
        print(f"      epoch {epoch:2d}  loss {loss.item():.4f}  val macro F1 {f1:.4f}", flush=True)
        if f1 > best:
            best, best_state, wait = f1, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= m["patience"]:
                break
    model.load_state_dict(best_state)
    return model, probs


# ---------------------------------------------------------------- metrics

def binary(y: np.ndarray, score: np.ndarray, threshold: float, fprs: list[float]) -> dict:
    """Attack (any class but normal) vs normal."""
    b = (y != 0).astype(int)
    out = {"roc_auc": float(roc_auc_score(b, score)) if 0 < b.sum() < len(b) else float("nan")}
    for f in fprs:
        out[f"tpr_at_{f:g}_fpr"] = tpr_at_fpr(b, score, f)
    at = rates(b, score, threshold)
    out.update(detection_rate=at["tpr"], false_alarm_rate=at["fpr"], f1_at_threshold=at["f1"])
    return out


def evaluate(cfg: dict, data: WifiData, prob) -> tuple[dict, list[dict], float]:
    fprs = cfg["eval"]["fpr_targets"]
    p = {s: prob(data.X[s]) for s in ("val", "test")}
    score = {s: 1 - p[s][:, 0] for s in p}
    threshold = threshold_at_fpr(score["val"][data.y["val"] == 0], cfg["eval"]["threshold_fpr"])
    metrics = {}
    for s in ("val", "test"):
        for k, v in binary(data.y[s], score[s], threshold, fprs).items():
            metrics[f"{s}_{k}"] = v
        pred = p[s].argmax(1)
        metrics[f"{s}_macro_f1"] = float(f1_score(data.y[s], pred, average="macro", zero_division=0))
        metrics[f"{s}_accuracy"] = float((pred == data.y[s]).mean())
    pred = p["test"].argmax(1)
    labels = list(range(len(data.classes)))
    recall = recall_score(data.y["test"], pred, labels=labels, average=None, zero_division=0)
    flagged = score["test"] > threshold
    per_class = [{"class": c, "test_frames": int((data.y["test"] == i).sum()), "recall": float(recall[i]),
                  "flagged_as_attack": float(flagged[data.y["test"] == i].mean()) if (data.y["test"] == i).any() else float("nan")}
                 for i, c in enumerate(data.classes)]
    return metrics, per_class, threshold


def unseen(cfg: dict, frames, attack: str, model_name: str, device: str) -> dict:
    """Train without one attack, then ask: are its test frames still flagged at the 1%-FPR threshold?"""
    data = build(cfg, frames, exclude=attack)
    a = data.classes.index(attack)
    _, prob = fit_lgbm(cfg, data) if model_name == "lgbm" else fit_mlp(cfg, data, device)
    val = 1 - prob(data.X["val"])[:, 0]
    threshold = threshold_at_fpr(val[data.y["val"] == 0], cfg["eval"]["threshold_fpr"])
    keep = (data.y["test"] == 0) | (data.y["test"] == a)
    y, score = (data.y["test"][keep] == a).astype(int), 1 - prob(data.X["test"][keep])[:, 0]
    at = rates(y, score, threshold)
    return {"model": model_name, "held_out": attack, "test_frames": int(y.sum()), "detection_rate": at["tpr"],
            "false_alarm_rate": at["fpr"], "roc_auc": float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")}


# ---------------------------------------------------------------- the run

def save(cfg: dict, name: str, model, data: WifiData, threshold: float) -> None:
    folder = REPO_ROOT / "checkpoints" / "wifi"
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"classes": data.classes, "featurizer": data.featurizer, "threshold": threshold, "features": data.features}
    if name == "lgbm":
        model.save_model(folder / "lgbm.txt", num_iteration=model.best_iteration)
        torch.save(meta, folder / "lgbm_meta.pt")
    else:
        torch.save({**meta, "state": model.state_dict(), "block_dims": cfg["wifi"]["mlp"]["block_dims"],
                    "dropout": cfg["wifi"]["mlp"]["dropout"]}, folder / "mlp.pt")
    print(f"      checkpoints/wifi/{'lgbm.txt' if name == 'lgbm' else 'mlp.pt'}")


def drift_check(cfg: dict, smoke: bool) -> None:
    """Adversarial validation on normal traffic: a model tries to tell training-period frames from test-period frames.
    ROC-AUC 0.5 means the two periods look alike; higher means normal traffic changes during the captures."""
    import lightgbm as lgb

    d = cfg["wifi"]["drift_check"]
    cfg = copy.deepcopy(cfg)
    cfg["wifi"]["data"]["max_rows_per_class"] = 2000 if smoke else d["max_rows_per_class"]
    stages = Stages(["Read and split the captures", "Build features", "Train-period vs test-period model"])
    stages.next()
    frames = load_frames(cfg)
    stages.next()
    data = build(cfg, frames)
    stages.next()
    X = np.vstack([data.X["train"][data.y["train"] == 0], data.X["test"][data.y["test"] == 0]])
    y = np.r_[np.zeros((data.y["train"] == 0).sum()), np.ones((data.y["test"] == 0).sum())]
    order = np.random.default_rng(cfg["seed"]).permutation(len(y))
    cut = int(0.7 * len(y))
    params = {"objective": "binary", "num_leaves": 31, "verbose": -1, "seed": cfg["seed"], "deterministic": True,
              "force_col_wise": True}
    model = lgb.train(params, lgb.Dataset(X[order[:cut]], y[order[:cut]]), 20 if smoke else d["rounds"])
    auc = float(roc_auc_score(y[order[cut:]], model.predict(X[order[cut:]])))
    gain = model.feature_importance("gain")
    top = sorted(zip(gain / gain.sum(), data.features), reverse=True)[:5]
    print(f"      ROC-AUC train period vs test period (normal frames): {auc:.3f}")
    for share, name in top:
        print(f"      {100 * share:5.1f}%  {name}")
    if not smoke:
        log_metrics(REPO_ROOT / "results" / "wifi_drift.csv", "wifi_drift_check",
                    {"roc_auc": auc, **{f"top{i + 1}": f"{n} ({100 * s:.1f}%)" for i, (s, n) in enumerate(top)}},
                    normal_frames=len(y))
    stages.finish()


def tune(cfg: dict, smoke: bool) -> None:
    """Each setting of wifi.tune.grid, scored on validation only. No test numbers, no saved model."""
    t = cfg["wifi"]["tune"]
    keys = list(t["grid"])
    combos = list(itertools.product(*(t["grid"][k] for k in keys)))
    stages = Stages(["Read and split the captures", "Build features", f"Try {len(combos)} LightGBM settings"])
    stages.next()
    frames = load_frames(cfg)
    stages.next()
    data = build(cfg, frames)
    stages.next()
    rows = []
    for values in combos:
        c = copy.deepcopy(cfg)
        c["wifi"]["lgbm"]["params"].update(dict(zip(keys, values)))
        c["wifi"]["lgbm"]["rounds"] = 20 if smoke else t["rounds"]
        model, prob = fit_lgbm(c, data)  # fit_lgbm reads only the train and validation parts
        p = prob(data.X["val"])
        score = 1 - p[:, 0]
        thr = threshold_at_fpr(score[data.y["val"] == 0], cfg["eval"]["threshold_fpr"])
        m = {f"val_{k}": v for k, v in binary(data.y["val"], score, thr, cfg["eval"]["fpr_targets"]).items()}
        m["val_macro_f1"] = float(f1_score(data.y["val"], p.argmax(1), average="macro", zero_division=0))
        rows.append({**dict(zip(keys, values)), "best_round": model.best_iteration, **m})
        print(f"      {dict(zip(keys, values))}  val macro F1 {m['val_macro_f1']:.4f}  "
              f"val TPR@1% {m['val_tpr_at_0.01_fpr']:.4f}  round {model.best_iteration}", flush=True)
    best = max(rows, key=lambda r: r[t["pick_by"]])
    if not smoke:
        log_rows(REPO_ROOT / "results" / "wifi_tuning.csv", rows, run="wifi_lgbm_tune")
    stages.finish()
    print(f"\nBest by {t['pick_by']}: {', '.join(f'{k}={best[k]}' for k in keys)} ({best[t['pick_by']]:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Wi-Fi attack detection (WPA3 Attacks Dataset)")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--unseen", action="store_true", help="also leave each attack type out of training")
    parser.add_argument("--drift-check", action="store_true", help="train-period vs test-period normal frames (results/wifi_drift.csv)")
    parser.add_argument("--tune", action="store_true", help="try the LightGBM settings in wifi.tune on validation only")
    parser.add_argument("--skip-main", action="store_true", help="with --unseen: only the leave-one-attack-out runs")
    parser.add_argument("--no-radio", action="store_true", help="drop signal strength and channel fields too")
    parser.add_argument("--smoke", action="store_true", help="a few thousand frames, a few rounds; saves nothing")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="change settings for this run")
    args = parser.parse_args()
    cfg = apply_overrides(load_config(), args.set)
    if args.smoke:
        cfg["wifi"]["data"]["max_rows_per_class"] = 2000
        cfg["wifi"]["lgbm"]["rounds"] = 20
        cfg["wifi"]["mlp"]["epochs"] = 2
    if args.tune:
        tune(cfg, args.smoke)
        return
    if args.drift_check:
        drift_check(cfg, args.smoke)
        return
    tag = ""
    if args.no_radio:
        cfg["wifi"]["data"]["drop"] = [*cfg["wifi"]["data"]["drop"], *cfg["wifi"]["data"]["radio"]]
        tag = "_noradio"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.skip_main and not args.unseen:
        parser.error("--skip-main only makes sense with --unseen")
    main_models = [] if args.skip_main else args.models
    names = ["Read and split the captures", "Build features"] + [f"Train and evaluate {m}" for m in main_models]
    names += [f"Unseen attacks ({m})" for m in args.models] if args.unseen else []
    stages = Stages(names)

    stages.next()
    frames = load_frames(cfg)
    stages.next()
    data = build(cfg, frames)
    sizes = {s: len(data.y[s]) for s in data.y}
    print(f"      {len(data.classes)} classes: {', '.join(data.classes)}")
    print(f"      {len(data.features)} features; frames {sizes}; device {device}")

    run_extra = {"classes": len(data.classes), "features": len(data.features), **{f"{s}_frames": n for s, n in sizes.items()}}
    for name in main_models:
        stages.next()
        model, prob = fit_lgbm(cfg, data) if name == "lgbm" else fit_mlp(cfg, data, device)
        metrics, per_class, threshold = evaluate(cfg, data, prob)
        for k in ("test_tpr_at_0.01_fpr", "test_tpr_at_0.001_fpr", "test_roc_auc", "test_false_alarm_rate", "test_macro_f1"):
            print(f"      {k:28s}{metrics[k]:.4f}")
        if not args.smoke:
            log_metrics(REPO_ROOT / "results" / "wifi.csv", f"wifi_{name}{tag}", metrics, **run_extra)
            log_rows(REPO_ROOT / "results" / "wifi_classes.csv", per_class, run=f"wifi_{name}{tag}")
            if not tag:  # the page uses the full model
                save(cfg, name, model, data, threshold)

    if args.unseen:
        u = cfg["wifi"]["unseen"]
        if not args.smoke:  # the smoke settings are already smaller
            cfg = copy.deepcopy(cfg)
            cfg["wifi"]["data"]["max_rows_per_class"] = u["max_rows_per_class"]
            cfg["wifi"]["lgbm"]["rounds"], cfg["wifi"]["mlp"]["epochs"] = u["lgbm_rounds"], u["mlp_epochs"]
            frames = load_frames(cfg)
        for name in args.models:
            stages.next()
            rows = []
            for attack in data.classes[1:]:
                rows.append(unseen(cfg, frames, attack, name, device))
                r = rows[-1]
                print(f"      without {attack:28s} detected {r['detection_rate']:.3f}  false alarms {r['false_alarm_rate']:.3f}", flush=True)
            if not args.smoke:
                log_rows(REPO_ROOT / "results" / "wifi_unseen.csv", rows, run=f"wifi_{name}{tag}_unseen")
    stages.finish()
    if args.smoke:
        print("\nSmoke run: nothing was saved.")


if __name__ == "__main__":
    main()
