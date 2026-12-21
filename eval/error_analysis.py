"""WP5: which challenge files do the models still miss, and what do those files have in common?

    python -m eval.error_analysis                       # ZeroDrift checkpoint, compared with our LightGBM
    python -m eval.error_analysis --compare lgbm lgbm_official
    python -m eval.error_analysis --set data.file_type=Win64

Needs the ZeroDrift checkpoint, the saved scores of the other models (results/scores/<file_type>/<run>.parquet,
written by train/train_lgbm.py) and data/raw/challenge.zip, which holds tags the arrays do not keep: how many
antivirus engines detect each file today, and whether it is signed.

Every decision uses the threshold that gives 1% FPR on the validation weeks, as in the main results.

Outputs, in results/error_analysis/<file_type>/:
    groups.csv           detection rate by group: family known from training, antivirus detections, signature, period
    families.csv         detection rate of each family with at least MIN_FAMILY challenge files
    threshold_curve.csv  challenge detection and test results as more false alarms are allowed
    missed.csv           every challenge file ZeroDrift misses, with its tags and nearest training files
results/error_analysis.csv  one summary row per analysis
"""
import argparse
import json
import zipfile

import numpy as np
import polars as pl

from data.dataset import load_split
from eval.embeddings import load_embeddings, nearest, run_config
from eval.evaluate import rates, scores_path, threshold_at_fpr
from utils.config import REPO_ROOT, apply_overrides, load_config
from utils.results import log_metrics

FPR_STEPS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
MIN_FAMILY = 5     # families with fewer challenge files go into one row
NEIGHBOURS = 10    # training files compared with each challenge file
AV_BINS = (0.10, 0.20)  # share of antivirus engines that detect the file today


def challenge_tags(cfg: dict) -> pl.DataFrame:
    """Tags of the challenge files that the feature arrays leave out. Read from the zip once, then cached."""
    file_type = cfg["data"]["file_type"]
    cache = REPO_ROOT / cfg["paths"]["processed"] / file_type / "tags_challenge.parquet"
    if cache.exists():
        return pl.read_parquet(cache)
    zip_path = REPO_ROOT / cfg["paths"]["data_root"] / "challenge.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"{zip_path} is missing. Run python -m scripts.download_data first")
    rows, seen = [], set()
    with zipfile.ZipFile(zip_path) as zf:
        for member in sorted(n for n in zf.namelist() if n.endswith(".jsonl")):
            with zf.open(member) as lines:
                for line in lines:
                    r = json.loads(line)
                    if r["file_type"] != file_type or r["sha256"] in seen:
                        continue
                    seen.add(r["sha256"])
                    detected, engines = (int(v) for v in r["detection_ratio"].split("/"))
                    rows.append({
                        "sha256": r["sha256"], "av_detected": detected, "av_engines": engines,
                        "signed": r["authenticode"]["num_certs"] > 0, "behavior": ",".join(r["behavior"]) or None,
                    })
    tags = pl.DataFrame(rows, schema={"sha256": pl.String, "av_detected": pl.Int16, "av_engines": pl.Int16,
                                      "signed": pl.Boolean, "behavior": pl.String})
    cache.parent.mkdir(parents=True, exist_ok=True)
    tags.write_parquet(cache)
    return tags


def saved_scores(cfg: dict, run: str, metas: dict[str, pl.DataFrame]) -> dict[str, np.ndarray] | None:
    """Scores saved by another model, in the row order of each split. None if that model has no saved scores."""
    path = scores_path(cfg, run)
    if not path.exists():
        return None
    table = pl.read_parquet(path)
    out = {}
    for split, meta in metas.items():
        part = table.filter(pl.col("split") == split)
        if part["sha256"].to_list() != meta["sha256"].to_list():
            raise ValueError(f"{path.name}: the {split} rows do not match the current data. Score the model again")
        out[split] = part["score"].to_numpy()
    return out


def threshold_curve(y_val: np.ndarray, models: dict, y_test: np.ndarray) -> pl.DataFrame:
    """For each allowed validation FPR: the threshold, test TPR and FPR, and the share of challenge files caught."""
    rows = []
    for name, s in models.items():
        for fpr in FPR_STEPS:
            t = threshold_at_fpr(s["val"][y_val == 0], fpr)
            r = rates(y_test, s["test"], t)
            rows.append({"model": name, "val_fpr": fpr, "threshold": t, "test_tpr": r["tpr"], "test_fpr": r["fpr"],
                         "challenge_detection": float((s["challenge"] > t).mean())})
    return pl.DataFrame(rows)


def av_group(detected: int, engines: int) -> str:
    share = detected / engines
    if share < AV_BINS[0]:
        return f"under {AV_BINS[0]:.0%} of engines"
    if share < AV_BINS[1]:
        return f"{AV_BINS[0]:.0%}-{AV_BINS[1]:.0%} of engines"
    return f"{AV_BINS[1]:.0%} or more of engines"


def describe_challenge(run_cfg: dict, tags: pl.DataFrame) -> pl.DataFrame:
    """One row per challenge file: its family, how often that family appears in training, period and tags."""
    train, challenge = load_split(run_cfg, "train"), load_split(run_cfg, "challenge")
    train_counts = train.meta.filter(pl.col("label") == 1).group_by("family").len("train_count")
    d = run_cfg["data"]

    def period(week: int) -> str:
        for name, key in (("training weeks", "train_weeks"), ("validation weeks", "val_weeks"), ("test weeks", "test_weeks")):
            if d[key][0] <= week <= d[key][1]:
                return name
        return "other weeks"

    table = (
        challenge.meta.select("sha256", "family", "week")
        .with_row_index("row")
        .join(train_counts, on="family", how="left", maintain_order="left")
        .join(tags, on="sha256", how="left", maintain_order="left")
        .with_columns(pl.col("train_count").fill_null(0))
    )
    if table["av_detected"].null_count():
        raise ValueError("Some challenge files have no tags. Delete tags_challenge.parquet and run again")
    known = pl.when(pl.col("family").is_null()).then(pl.lit("no family label"))
    known = known.when(pl.col("train_count") >= d["family_class_min"]).then(pl.lit(f"family with {d['family_class_min']}+ training files"))
    known = known.when(pl.col("train_count") > 0).then(pl.lit(f"family with 1-{d['family_class_min'] - 1} training files"))
    known = known.otherwise(pl.lit("family not in training"))
    return table.with_columns(
        known.alias("family_known"),
        pl.struct("av_detected", "av_engines").map_elements(lambda r: av_group(r["av_detected"], r["av_engines"]), return_dtype=pl.String).alias("av_group"),
        pl.col("week").map_elements(period, return_dtype=pl.String).alias("period"),
        pl.when(pl.col("signed")).then(pl.lit("signed")).otherwise(pl.lit("not signed")).alias("signature"),
    )


def _group_rank(group: str) -> int:
    """Natural order of the groups in a table: fewest antivirus detections first, earliest weeks first."""
    order = ("under", "%-", "or more", "no family", "+ training", "1-", "not in training", "not signed", "signed",
             "training weeks", "validation weeks", "test weeks")
    return next((i for i, key in enumerate(order) if key in group), len(order))


def group_table(files: pl.DataFrame, caught: dict[str, np.ndarray]) -> pl.DataFrame:
    """Detection rate of every model in every group of every grouping."""
    flags = files.with_columns(*(pl.Series(f"caught_{m}", c) for m, c in caught.items()))
    parts = []
    for grouping in ("family_known", "av_group", "signature", "period"):
        parts.append(
            flags.group_by(pl.col(grouping).alias("group"))
            .agg(pl.len().alias("files"), *(pl.col(f"caught_{m}").mean().alias(f"detected_{m}") for m in caught))
            .with_columns(pl.lit(grouping).alias("grouping"))
            .sort(pl.col("group").map_elements(_group_rank, return_dtype=pl.Int32), "group")
        )
    return pl.concat(parts).select("grouping", "group", "files", *(f"detected_{m}" for m in caught))


def family_table(files: pl.DataFrame, caught: dict[str, np.ndarray]) -> pl.DataFrame:
    """Detection rate per family; small families are pooled, files without a family get their own row."""
    counts = files["family"].value_counts()
    big = set(counts.filter(pl.col("family").is_not_null() & (pl.col("count") >= MIN_FAMILY))["family"])
    name = (
        pl.when(pl.col("family").is_null()).then(pl.lit("(no family label)"))
        .when(pl.col("family").is_in(list(big))).then(pl.col("family"))
        .otherwise(pl.lit(f"(families with under {MIN_FAMILY} files)"))
    )
    return (
        files.with_columns(name.alias("family"), *(pl.Series(f"caught_{m}", c) for m, c in caught.items()))
        .group_by("family")
        .agg(pl.len().alias("files"), pl.col("train_count").max(), *(pl.col(f"caught_{m}").mean().alias(f"detected_{m}") for m in caught))
        .sort(["files", "family"], descending=[True, False])
    )


def neighbour_table(emb: dict, train_y: np.ndarray, train_meta: pl.DataFrame) -> pl.DataFrame:
    """For each challenge file: the share of malware among its nearest training files, and the closest one."""
    idx, sim = nearest(emb["train"]["z"], emb["challenge"]["z"], NEIGHBOURS)
    return pl.DataFrame({
        "malware_neighbours": train_y[idx].mean(axis=1),
        "nearest_label": train_y[idx[:, 0]].astype(np.int8),
        "nearest_family": train_meta["family"].gather(idx[:, 0]),
        "nearest_similarity": sim[:, 0].astype(np.float64).round(4),
    })


def analyse(cfg: dict, run: str, compare: list[str]) -> tuple[dict, dict[str, pl.DataFrame]]:
    """Run every analysis. Returns the summary row and the tables to save."""
    emb, _, ckpt = load_embeddings(cfg, run)
    run_cfg = run_config(cfg, ckpt)
    splits = {s: load_split(run_cfg, s) for s in ("train", "val", "test", "challenge")}
    models = {run: {s: emb[s]["logit"] for s in ("val", "test", "challenge")}}
    for other in compare:
        scores = saved_scores(run_cfg, other, {s: splits[s].meta for s in ("val", "test", "challenge")})
        if scores is None:
            print(f"No saved scores for {other}, skipped. Run its training script first (e.g. python -m train.train_lgbm)")
        else:
            models[other] = scores

    fpr = cfg["eval"]["threshold_fpr"]
    y_val = splits["val"].y
    thresholds = {m: threshold_at_fpr(s["val"][y_val == 0], fpr) for m, s in models.items()}
    caught = {m: models[m]["challenge"] > t for m, t in thresholds.items()}

    files = describe_challenge(run_cfg, challenge_tags(run_cfg))
    neighbours = neighbour_table(emb, splits["train"].y, splits["train"].meta)
    curve = threshold_curve(y_val, models, splits["test"].y)

    main = caught[run]
    summary = {
        "compare": " ".join(m for m in models if m != run),  # the models that had saved scores
        "challenge_files": len(main),
        **{f"detected_{m}": float(c.mean()) for m, c in caught.items()},
        "malware_neighbours_caught": float(neighbours["malware_neighbours"].to_numpy()[main].mean()),
        "malware_neighbours_missed": float(neighbours["malware_neighbours"].to_numpy()[~main].mean()),
        "missed_nearest_is_benign": float((neighbours["nearest_label"].to_numpy()[~main] == 0).mean()),
    }
    for fpr_step in (0.02, 0.05):
        row = curve.filter((pl.col("model") == run) & (pl.col("val_fpr") == fpr_step)).row(0, named=True)
        summary[f"detected_{run}_at_{fpr_step:g}fpr"] = row["challenge_detection"]
    for other in [m for m in models if m != run]:
        summary[f"caught_by_both_{other}"] = float((main & caught[other]).mean())
        summary[f"only_{run}_vs_{other}"] = float((main & ~caught[other]).mean())
        summary[f"only_{other}"] = float((~main & caught[other]).mean())
        summary[f"missed_by_both_{other}"] = float((~main & ~caught[other]).mean())

    missed = (
        pl.concat([files, neighbours], how="horizontal")
        .with_columns(pl.Series(f"logit_{run}", models[run]["challenge"]).round(4),
                      *(pl.Series(f"caught_{m}", c) for m, c in caught.items() if m != run))
        .filter(~pl.Series(main))
        .select("sha256", "family", "train_count", "week", "period", "av_detected", "av_engines", "signed", "behavior",
                f"logit_{run}", *(f"caught_{m}" for m in caught if m != run), "malware_neighbours", "nearest_label",
                "nearest_family", "nearest_similarity")
        .sort(f"logit_{run}")
    )
    tables = {
        "groups": group_table(files, caught),
        "families": family_table(files, caught),
        "threshold_curve": curve,
        "missed": missed,
    }
    return summary, tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Which challenge files are missed, and why")
    parser.add_argument("--run", default="zerodrift", help="ZeroDrift checkpoint name")
    parser.add_argument("--compare", nargs="*", default=["lgbm"], help="other runs with saved scores")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="change settings for this run")
    args = parser.parse_args()

    cfg = apply_overrides(load_config(), args.set)
    file_type = cfg["data"]["file_type"]
    summary, tables = analyse(cfg, args.run, args.compare)
    results = REPO_ROOT / cfg["paths"]["results"]
    out = results / "error_analysis" / file_type
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_csv(out / f"{name}.csv")
    log_metrics(results / "error_analysis.csv", args.run, summary, file_type=file_type)

    print(f"\nChallenge files missed by {args.run}: {len(tables['missed'])} of {summary['challenge_files']}")
    for name, value in summary.items():
        print(f"  {name:36s}{value:.4f}" if isinstance(value, float) else f"  {name:36s}{value}")
    with pl.Config(tbl_rows=40, tbl_cols=12, tbl_width_chars=140, float_precision=3):
        print(tables["groups"])
        print(tables["families"])
    print(f"Tables in {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}")


if __name__ == "__main__":
    main()
