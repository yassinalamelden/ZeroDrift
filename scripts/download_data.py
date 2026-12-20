"""WP1: download the EMBER2024 subset named in the config and turn it into arrays.

Safety: this pulls feature JSONL only. Never download the separate EMBER2024-capa dataset.

    python -m scripts.download_data              # full run, uses configs/config.yaml
    python -m scripts.download_data --limit 50   # 50 rows per week, for a quick check
    python -m scripts.download_data --set data.file_type=Win64

Output, in data/processed/<file_type>/ (or <file_type>_sample/ with --limit):
    X_{train,test,challenge}.npy         raw float32 features, shape (rows, 2568)
    meta_{train,test,challenge}.parquet  one row per X row, in the same order

The weekly files are read straight from the zips, because Win64 needs 34 GB unpacked.
Finished weeks are kept in parts/ until the split is complete, so a stopped run resumes.
"""
import argparse
import json
import multiprocessing
import os
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from itertools import islice
from pathlib import Path

# One math thread per worker process. The default reserves memory for every CPU core in each worker.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import polars as pl
from tqdm import tqdm

from utils.config import REPO_ROOT, apply_overrides, load_config

REPO_ID = "joyce8/EMBER2024"
FILE_TYPES = ("Win32", "Win64", "Dot_Net")
FIRST_WEEK_START = date(2023, 9, 24)
CHUNK = 10_000

META_SCHEMA = {
    "sha256": pl.String,
    "label": pl.Int8,
    "family": pl.String,
    "week": pl.Int16,
    "file_type": pl.String,
    "first_submission_date": pl.Int64,
}


def download_zip(name: str, raw_dir: Path, revision: str) -> Path:
    """Download one archive into raw_dir. A complete file that is already there is reused."""
    os.environ.setdefault("HF_HOME", str(raw_dir / ".hf"))  # keep caches next to the data
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(REPO_ID, name, repo_type="dataset", revision=revision, local_dir=raw_dir))


def week_of(member: str) -> int:
    """Week number (1-64) from a name such as 2023-09-24_2023-09-30_Win64_train.jsonl."""
    days = (date.fromisoformat(Path(member).name[:10]) - FIRST_WEEK_START).days
    if days < 0 or days % 7:
        raise ValueError(f"Unexpected week start in {member}")
    return days // 7 + 1


def part_paths(parts_dir: Path, week: int) -> tuple[Path, Path]:
    return parts_dir / f"X_{week:02d}.npy", parts_dir / f"meta_{week:02d}.parquet"


def unique_records(lines, file_type: str):
    """Yield each file of the wanted type once.

    The published .NET and Win64 archives list every file twice. The challenge files mix all file types.
    """
    seen = set()
    for line in lines:
        record = json.loads(line)
        if record["file_type"] == file_type and record["sha256"] not in seen:
            seen.add(record["sha256"])
            yield record


def vectorize_week(zip_path: Path, member: str, parts_dir: Path, file_type: str, limit: int | None, extractor=None) -> int:
    """Vectorize one weekly file. The metadata file is written last and marks the week as done."""
    week = week_of(member)
    x_path, meta_path = part_paths(parts_dir, week)
    if meta_path.exists():
        return week
    if extractor is None:
        from thrember import PEFeatureExtractor

        extractor = PEFeatureExtractor()

    vectors, meta = [], []
    with zipfile.ZipFile(zip_path) as zf, zf.open(member) as lines:
        for r in islice(unique_records(lines, file_type), limit):
            if r["label"] not in (0, 1):
                raise ValueError(f"Unexpected label {r['label']} in {member}")
            if r["week_id"] + 1 != week:
                raise ValueError(f"week_id {r['week_id']} does not match {member}")
            vectors.append(extractor.process_raw_features(r))
            meta.append((r["sha256"], r["label"], r["family"] or None, week, r["file_type"], r["first_submission_date"]))

    X = np.stack(vectors) if vectors else np.empty((0, extractor.dim), dtype=np.float32)
    np.save(x_path, X)
    tmp = meta_path.with_suffix(".tmp")
    pl.DataFrame(meta, schema=META_SCHEMA, orient="row").write_parquet(tmp)
    os.replace(tmp, meta_path)
    return week


def merge_parts(parts_dir: Path, weeks: list[int], x_path: Path, meta_path: Path) -> None:
    """Join the weekly parts in time order, then remove them.

    A few files are listed in two weeks. Only their first appearance is kept.
    """
    meta = pl.concat([pl.read_parquet(part_paths(parts_dir, w)[1]) for w in weeks])
    parts = [np.load(part_paths(parts_dir, w)[0], mmap_mode="r") for w in weeks]
    if sum(map(len, parts)) != len(meta):
        raise ValueError(f"{sum(map(len, parts))} feature rows but {len(meta)} metadata rows")
    keep = meta["sha256"].is_first_distinct().to_numpy()
    meta = meta.filter(keep)
    tmp = x_path.with_suffix(".tmp")
    X = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(meta), parts[0].shape[1]))
    read = written = 0
    for part in parts:
        rows = part[keep[read : read + len(part)]]
        X[written : written + len(rows)] = rows
        read += len(part)
        written += len(rows)
    X.flush()
    del X, part, parts  # Windows cannot rename or delete files that are still mapped
    os.replace(tmp, x_path)
    meta.write_parquet(meta_path)
    shutil.rmtree(parts_dir)


def build_split(zip_path: Path, split: str, out_dir: Path, file_type: str, workers: int, limit: int | None = None) -> None:
    """Create X_<split>.npy and meta_<split>.parquet from one archive."""
    x_path, meta_path = out_dir / f"X_{split}.npy", out_dir / f"meta_{split}.parquet"
    if meta_path.exists():
        print(f"{split}: already built, skipping (delete {meta_path} to rebuild)")
        return
    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(n for n in zf.namelist() if n.endswith(".jsonl"))
    parts_dir = out_dir / "parts" / split
    parts_dir.mkdir(parents=True, exist_ok=True)
    # spawn, not fork: a forked worker can hang on locks that Polars threads hold in the parent (Linux, Kaggle, Colab).
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(vectorize_week, zip_path, m, parts_dir, file_type, limit) for m in members]
        for job in tqdm(as_completed(jobs), total=len(jobs), desc=split, unit="week"):
            job.result()
    merge_parts(parts_dir, [week_of(m) for m in members], x_path, meta_path)


def check_split(split: str, out_dir: Path, weeks: tuple[int, int]) -> None:
    """Fail loudly if a split breaks the rules the experiments rely on."""
    X = np.load(out_dir / f"X_{split}.npy", mmap_mode="r")
    meta = pl.read_parquet(out_dir / f"meta_{split}.parquet")
    if len(X) != len(meta):
        raise ValueError(f"{split}: {len(X)} feature rows but {len(meta)} metadata rows")
    if not meta["week"].is_between(*weeks).all():
        raise ValueError(f"{split}: rows outside weeks {weeks}")
    if meta["sha256"].n_unique() != len(meta):
        raise ValueError(f"{split}: duplicate files")
    if not all(np.isfinite(X[i : i + CHUNK]).all() for i in range(0, len(X), CHUNK)):
        raise ValueError(f"{split}: NaN or infinite features")
    n_mal = int(meta["label"].sum())
    print(f"{split}: {len(X):,} rows x {X.shape[1]}, {n_mal:,} malicious, {len(X) - n_mal:,} benign, "
          f"weeks {meta['week'].min()}-{meta['week'].max()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and vectorize EMBER2024")
    parser.add_argument("--limit", type=int, help="rows per week; writes to a separate <file_type>_sample folder")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="change settings, e.g. data.file_type=Win64")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    cfg = apply_overrides(load_config(), args.set)
    data = cfg["data"]
    file_type = data["file_type"]
    if file_type not in FILE_TYPES:
        raise ValueError(f"data.file_type must be one of {FILE_TYPES}, got {file_type!r}")
    raw_dir = REPO_ROOT / cfg["paths"]["data_root"]
    out_dir = REPO_ROOT / cfg["paths"]["processed"] / (f"{file_type}_sample" if args.limit else file_type)

    train_weeks = (data["train_weeks"][0], data["val_weeks"][1])  # validation is the end of the train files
    test_weeks = tuple(data["test_weeks"])
    splits = {"train": (f"{file_type}_train.zip", train_weeks), "test": (f"{file_type}_test.zip", test_weeks)}
    if data["include_challenge"]:
        splits["challenge"] = ("challenge.zip", (train_weeks[0], test_weeks[1]))

    for split, (zip_name, weeks) in splits.items():
        zip_path = download_zip(zip_name, raw_dir, data["hf_revision"])
        build_split(zip_path, split, out_dir, file_type, data["vectorize_workers"], args.limit)
        check_split(split, out_dir, weeks)


if __name__ == "__main__":
    main()
