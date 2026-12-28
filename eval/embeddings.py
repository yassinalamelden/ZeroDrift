"""WP5: what the ZeroDrift embedding has learned, and the 2D map of it.

    python -m eval.embeddings                      # checkpoint "zerodrift" of data.file_type
    python -m eval.embeddings --run old_window     # any other checkpoint
    python -m eval.embeddings --set data.file_type=Win64

ZeroDrift was trained with malicious/benign labels only, never with families. This script checks whether
files of the same malware family still end up close together in its 128-number embedding:

    1. Embed every file of every split once and keep the result (cached, git-ignored).
    2. Family test: for test malware, find the nearest training malware and check whether it has the same family.
       The same test on the scaled input features is the reference point.
    3. Map: fit UMAP on a sample of the training weeks, then place test and challenge files on it.

Outputs:
    results/embeddings/<file_type>/<run>.npz          logits and embeddings of all splits (cache, git-ignored)
    results/embeddings.csv                            one row of family scores per run
    results/embedding_map/<file_type>/<run>.csv       2D positions, drawn by `python -m eval.plots`
"""
import argparse
import copy
import inspect
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F
from tqdm import tqdm

from data.dataset import features_available, load_split
from data.preprocess import Scaler
from models.checkpoint import checkpoint_path, load_checkpoint
from models.resmlp import ZeroDrift
from utils.config import REPO_ROOT, apply_overrides, load_config
from utils.results import log_metrics

ALL_SPLITS = ("train", "val", "test", "challenge")
MAP_FAMILIES = 8         # the most common training families get their own panel on the map
MAP_PER_FAMILY = 1_000   # training files per family on the map
MAP_BENIGN = 5_000
MAP_OTHER = 3_000        # malware of other families or without a family
MAP_TEST = 5_000         # test files placed on the map
FAMILY_REF = 50_000      # at most this many training malware files as neighbours in the family test
FAMILY_QUERY = 10_000    # at most this many test malware files are checked


def run_config(cfg: dict, ckpt: dict) -> dict:
    """The data settings the checkpoint was trained with, and the paths of this machine."""
    run_cfg = copy.deepcopy(ckpt["cfg"])
    run_cfg["paths"] = copy.deepcopy(cfg["paths"])
    return run_cfg


@torch.no_grad()
def embed(model: ZeroDrift, scaler: Scaler, X: np.ndarray, batch: int = 4096, desc: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Logits and embeddings of raw feature rows, read in batches so memory-mapped arrays stay on disk."""
    model.eval()
    device = next(model.parameters()).device
    logits, zs = [], []
    for i in tqdm(range(0, len(X), batch), desc=desc, unit="batch", disable=desc is None, dynamic_ncols=True):
        logit, z = model(torch.from_numpy(scaler.transform(X[i : i + batch])).to(device))
        logits.append(logit.double().cpu())
        zs.append(z.cpu())
    if not logits:
        return np.empty(0), np.empty((0, model.classifier.in_features), dtype=np.float32)
    return torch.cat(logits).numpy(), torch.cat(zs).numpy()


def cache_path(cfg: dict, run: str) -> Path:
    return REPO_ROOT / cfg["paths"]["results"] / "embeddings" / cfg["data"]["file_type"] / f"{run}.npz"


def load_embeddings(cfg: dict, run: str, device: str = "cpu") -> tuple[dict, Scaler, dict]:
    """Logits and embeddings for all splits of a checkpoint, computed once and then read from the cache.

    Returns ({split: {"logit": ..., "z": ...}}, scaler, checkpoint). Rows follow load_split(run_cfg, split).
    The cache is rebuilt when the checkpoint is newer than it.
    """
    ckpt_file = checkpoint_path(cfg, run)
    model, scaler, ckpt = load_checkpoint(ckpt_file, device)
    run_cfg = run_config(cfg, ckpt)
    path = cache_path(cfg, run)
    # Without the feature arrays (the hosted demo) the cache cannot be rebuilt, so it is used whatever its date.
    can_rebuild = features_available(run_cfg)
    if path.exists() and (path.stat().st_mtime >= ckpt_file.stat().st_mtime or not can_rebuild):
        with np.load(path) as f:
            out = {s: {"logit": f[f"logit_{s}"], "z": f[f"z_{s}"]} for s in ALL_SPLITS}
        if all(len(out[s]["logit"]) == len(load_split(run_cfg, s).y) for s in ALL_SPLITS):
            return out, scaler, ckpt
    if not can_rebuild:
        raise FileNotFoundError(f"{path} is missing or does not match the data, and the feature arrays to rebuild it are not here")
    out = {}
    for split in ALL_SPLITS:
        logit, z = embed(model, scaler, load_split(run_cfg, split).X, desc=f"embedding {split}")
        out[split] = {"logit": logit, "z": z}
    path.parent.mkdir(parents=True, exist_ok=True)
    # float32 as computed: float16 would save space but creates ties between nearest neighbours
    np.savez(path, **{f"logit_{s}": v["logit"] for s, v in out.items()}, **{f"z_{s}": v["z"] for s, v in out.items()})
    return out, scaler, ckpt


def nearest(reference: np.ndarray, query: np.ndarray, k: int, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Indices and cosine similarities of the k nearest reference rows for each query row, best first."""
    ref = F.normalize(torch.from_numpy(np.ascontiguousarray(reference, dtype=np.float32)), dim=1)
    k = min(k, len(ref))
    idx, sim = [], []
    for i in range(0, len(query), chunk):
        q = F.normalize(torch.from_numpy(np.ascontiguousarray(query[i : i + chunk], dtype=np.float32)), dim=1)
        s, j = (q @ ref.T).topk(k, dim=1)
        idx.append(j)
        sim.append(s)
    if not idx:
        return np.empty((0, k), dtype=np.int64), np.empty((0, k), dtype=np.float32)
    return torch.cat(idx).numpy(), torch.cat(sim).numpy()


def family_scores(ref_vecs: np.ndarray, ref_fam: np.ndarray, query_vecs: np.ndarray, query_fam: np.ndarray, k: int = 10) -> dict:
    """How often the nearest neighbour (top-1), or the majority of the k nearest, has the query's family."""
    idx, _ = nearest(ref_vecs, query_vecs, k)
    neighbour_fam = ref_fam[idx]
    top1 = neighbour_fam[:, 0] == query_fam
    votes = np.array([_majority(row) for row in neighbour_fam])
    return {"top1": float(top1.mean()), f"top{k}_vote": float((votes == query_fam).mean())}


def _majority(row: np.ndarray):
    """Most common value; ties go to the value of the closer neighbour."""
    values, first, counts = np.unique(row, return_index=True, return_counts=True)
    best = counts.max()
    return values[first == first[counts == best].min()][0]


def family_test(emb: dict, scaler: Scaler, run_cfg: dict, seed: int) -> dict:
    """Nearest-neighbour family accuracy for test malware, in the embedding and in the scaled input features.

    Only families with at least data.family_class_min training files count, as for SupCon.
    """
    rng = np.random.default_rng(seed)
    train, test = load_split(run_cfg, "train"), load_split(run_cfg, "test")
    fam_train, fam_test = (s.meta["family"].fill_null("").to_numpy() for s in (train, test))
    counts = pl.Series("family", fam_train[(train.y == 1) & (fam_train != "")], dtype=pl.String).value_counts()
    kept = set(counts.filter(pl.col("count") >= run_cfg["data"]["family_class_min"])["family"])
    ref = np.flatnonzero((train.y == 1) & np.isin(fam_train, list(kept)))
    query = np.flatnonzero((test.y == 1) & np.isin(fam_test, list(kept)))
    if not len(ref) or not len(query):
        raise ValueError("No malware with a family in both the training and the test weeks")
    ref = np.sort(rng.choice(ref, min(len(ref), FAMILY_REF), replace=False))
    query = np.sort(rng.choice(query, min(len(query), FAMILY_QUERY), replace=False))

    result = {"families": len(kept), "reference_files": len(ref), "query_files": len(query)}
    emb_scores = family_scores(emb["train"]["z"][ref], fam_train[ref], emb["test"]["z"][query], fam_test[query])
    input_scores = family_scores(scaler.transform(train.X[ref]), fam_train[ref], scaler.transform(test.X[query]), fam_test[query])
    result.update({f"embedding_{k}": v for k, v in emb_scores.items()})
    result.update({f"input_{k}": v for k, v in input_scores.items()})
    # Chance level: always guessing the most common family
    result["most_common_family_share"] = float(pl.Series("family", fam_test[query], dtype=pl.String).value_counts()["count"].max() / len(query))
    return result


def map_sample(meta: pl.DataFrame, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Training rows for the map and the group each one is drawn in: a top family, other malware, or benign."""
    rng = np.random.default_rng(seed)
    fam = meta["family"].fill_null("").to_numpy()
    counts = pl.Series("family", fam[(y == 1) & (fam != "")], dtype=pl.String).value_counts()
    top = counts.sort(["count", "family"], descending=[True, False])["family"].head(MAP_FAMILIES).to_list()  # ties by name
    rows, groups = [], []
    for name in top:
        pick = np.flatnonzero((y == 1) & (fam == name))
        rows.append(rng.choice(pick, min(len(pick), MAP_PER_FAMILY), replace=False))
        groups += [name] * len(rows[-1])
    for name, mask, size in (("other malware", (y == 1) & ~np.isin(fam, top), MAP_OTHER), ("benign", y == 0, MAP_BENIGN)):
        pick = np.flatnonzero(mask)
        rows.append(rng.choice(pick, min(len(pick), size), replace=False))
        groups += [name] * len(rows[-1])
    return np.concatenate(rows), np.array(groups, dtype=object)


def build_map(emb: dict, run_cfg: dict, threshold: float, seed: int) -> pl.DataFrame:
    """Fit UMAP on a sample of the training weeks, then place test and challenge files on the same map."""
    import umap  # slow to import, so only here

    train, test, challenge = (load_split(run_cfg, s) for s in ("train", "test", "challenge"))
    ref_rows, ref_group = map_sample(train.meta, train.y, seed)
    rng = np.random.default_rng(seed)
    test_rows = np.sort(rng.choice(len(test.y), min(len(test.y), MAP_TEST), replace=False))
    options = {"n_neighbors": 30, "min_dist": 0.1, "metric": "cosine", "random_state": seed, "n_jobs": 1}
    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
        options["compatibility_layout"] = True  # the 0.5.x layout, so every teammate's umap-learn draws the same map
    reducer = umap.UMAP(**options)
    print(f"UMAP: fitting on {len(ref_rows):,} training files, then placing {len(test_rows):,} test and {len(challenge.y):,} challenge files")
    xy_ref = reducer.fit_transform(emb["train"]["z"][ref_rows])
    xy_new = reducer.transform(np.concatenate([emb["test"]["z"][test_rows], emb["challenge"]["z"]]))

    top = set(ref_group) - {"other malware", "benign"}

    def group_of(fam: np.ndarray, y: np.ndarray) -> list[str]:
        return ["benign" if lab == 0 else (f if f in top else "other malware") for f, lab in zip(fam, y)]

    parts = []
    for split, rows, xy, group in (
        ("train", ref_rows, xy_ref, list(ref_group)),
        ("test", test_rows, xy_new[: len(test_rows)], group_of(test.meta["family"].fill_null("").to_numpy()[test_rows], test.y[test_rows])),
        ("challenge", np.arange(len(challenge.y)), xy_new[len(test_rows) :],
         group_of(challenge.meta["family"].fill_null("").to_numpy(), challenge.y)),
    ):
        meta = (train if split == "train" else test if split == "test" else challenge).meta[rows]
        logit = emb[split]["logit"][rows]
        parts.append(pl.DataFrame({
            "split": split, "row": rows.astype(np.int64), "week": meta["week"], "label": meta["label"],
            "family": meta["family"], "group": group, "x": xy[:, 0].astype(np.float64).round(4),
            "y": xy[:, 1].astype(np.float64).round(4), "logit": logit.round(4), "flagged": logit > threshold,
        }))
    return pl.concat(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embeddings of a ZeroDrift checkpoint: family test and 2D map")
    parser.add_argument("--run", default="zerodrift", help="checkpoint name in checkpoints/<file_type>/")
    parser.add_argument("--no-map", action="store_true", help="skip UMAP (the slowest step)")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="change settings for this run")
    args = parser.parse_args()

    cfg = apply_overrides(load_config(), args.set)
    file_type, results = cfg["data"]["file_type"], REPO_ROOT / cfg["paths"]["results"]
    emb, scaler, ckpt = load_embeddings(cfg, args.run)
    run_cfg = run_config(cfg, ckpt)

    print("Family test: is the nearest training malware of the same family?")
    scores = family_test(emb, scaler, run_cfg, cfg["seed"])
    for name, value in scores.items():
        print(f"  {name:32s}{value:.4f}" if isinstance(value, float) else f"  {name:32s}{value:,}")
    log_metrics(results / "embeddings.csv", args.run, scores, file_type=file_type)

    if not args.no_map:
        table = build_map(emb, run_cfg, ckpt["threshold"], cfg["seed"])
        out = results / "embedding_map" / file_type / f"{args.run}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.write_csv(out)
        print(f"Map: {len(table):,} points in {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}")


if __name__ == "__main__":
    main()
