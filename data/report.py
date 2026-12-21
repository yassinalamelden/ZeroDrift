"""WP1: the data report. Class balance per week and the most common malware families.

    python -m data.report                              # data.file_type from the config
    python -m data.report --set data.file_type=Win64

Reads only the metadata written by scripts/download_data.py. Output, drawn by `python -m eval.plots`:
    results/data_report/<file_type>/weekly.csv     files per week and label, and the share of malware with a family
    results/data_report/<file_type>/families.csv   malware files per family in each split
"""
import argparse

import polars as pl

from data.dataset import processed_dir
from utils.config import REPO_ROOT, apply_overrides, load_config

SPLITS = ("train", "test", "challenge")


def read_meta(cfg: dict) -> pl.DataFrame:
    """Metadata of every split, with the split name and the role of each week (train, val or test)."""
    d = cfg["data"]
    parts = []
    for split in SPLITS:
        path = processed_dir(cfg) / f"meta_{split}.parquet"
        if split == "challenge" and not path.exists():
            continue
        parts.append(pl.read_parquet(path, columns=["sha256", "label", "family", "week"]).with_columns(pl.lit(split).alias("file")))
    meta = pl.concat(parts)
    role = pl.when(pl.col("file") == "challenge").then(pl.lit("challenge"))
    for name in ("train", "val", "test"):
        first, last = d[f"{name}_weeks"]
        role = role.when(pl.col("week").is_between(first, last)).then(pl.lit(name))
    return meta.with_columns(role.otherwise(pl.lit("unused")).alias("split"))


def weekly(meta: pl.DataFrame) -> pl.DataFrame:
    """One row per week of the train and test files: benign and malicious counts, and family coverage."""
    return (
        meta.filter(pl.col("file") != "challenge")
        .group_by("week", "split")
        .agg(
            (pl.col("label") == 0).sum().alias("benign"),
            (pl.col("label") == 1).sum().alias("malicious"),
            ((pl.col("label") == 1) & pl.col("family").is_not_null()).sum().alias("malicious_with_family"),
            pl.col("family").drop_nulls().n_unique().alias("families"),
        )
        .with_columns((pl.col("malicious_with_family") / pl.col("malicious")).round(4).alias("family_share"))
        .sort("week")
    )


def families(meta: pl.DataFrame) -> pl.DataFrame:
    """Malware files per family in each split, most common in training first. Files without a family are one row."""
    counts = (
        meta.filter(pl.col("label") == 1)
        .with_columns(pl.col("family").fill_null("(no family label)"))
        .group_by("family")
        .agg(*(((pl.col("split") == s).sum()).alias(s) for s in ("train", "val", "test", "challenge")))
    )
    return counts.sort(["train", "family"], descending=[True, False])


def main() -> None:
    parser = argparse.ArgumentParser(description="Class balance per week and the most common families")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="change settings, e.g. data.file_type=Win64")
    args = parser.parse_args()
    cfg = apply_overrides(load_config(), args.set)
    meta = read_meta(cfg)
    out = REPO_ROOT / cfg["paths"]["results"] / "data_report" / cfg["data"]["file_type"]
    out.mkdir(parents=True, exist_ok=True)
    w, f = weekly(meta), families(meta)
    w.write_csv(out / "weekly.csv")
    f.write_csv(out / "families.csv")

    malware = meta.filter(pl.col("label") == 1)
    print(f"{cfg['data']['file_type']}: {len(meta):,} files in {meta['week'].n_unique()} weeks")
    with pl.Config(tbl_rows=12):
        print(meta.group_by("split").agg(pl.len().alias("files"), pl.col("label").sum().alias("malicious")).sort("split"))
        print(f"Malware with a family label: {malware['family'].is_not_null().mean():.1%}, "
              f"{malware['family'].drop_nulls().n_unique():,} families")
        print(f.head(10))
    print(f"Tables in {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}")


if __name__ == "__main__":
    main()
