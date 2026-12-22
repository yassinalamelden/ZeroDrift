"""Issue #15 part 1: the WPA3 Attacks Dataset as arrays for the Wi-Fi attack models.

    python -m data.wifi            # list the captures, columns, classes and the split sizes (no training)

Dataset: Halbouni, Ong and Leow, "WPA3 Attacks Dataset", Mendeley Data, doi:10.17632/cxx5t5nw7z.3, CC BY 4.0.
One CSV per capture, one 802.11 frame per row, Wireshark field names as columns, and a label column.

Choices that keep the evaluation honest:
- Split in time: inside each capture, the frames of each class are cut in time order into train / validation /
  test (wifi.data.split), with a small gap at each cut so neighbouring frames do not leak across it.
  Splitting per class keeps an attack that happens in one burst from landing only in the training part.
- Drop identifiers (wifi.data.drop): addresses, SSIDs, frame numbers and raw times would let a model learn which
  lab device was the attacker instead of what the attack looks like.
- Everything that is learned from the data (which columns are numbers, the category lists, the scaling) is fitted
  on the training rows only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from data.preprocess import compress
from utils.config import REPO_ROOT

SPLITS = ("train", "val", "test")
INTERNAL = {"_row", "_label", "_capture", "_split"}  # added here; Wireshark's own _ws.col.* columns are kept


def captures(cfg: dict) -> list[Path]:
    raw = Path(cfg["wifi"]["data"]["raw_dir"])
    raw = raw if raw.is_absolute() else REPO_ROOT / raw
    files = sorted(raw.rglob("*.csv")) if raw.is_dir() else []
    if not files:
        raise FileNotFoundError(f"No CSV files in {raw}. Download the WPA3 Attacks Dataset there "
                                "(data.mendeley.com/datasets/cxx5t5nw7z/3).")
    return files


def first_present(columns: list[str], names: list[str], what: str, path: Path) -> str:
    found = next((n for n in names if n in columns), None)
    if found is None:
        raise ValueError(f"{path.name}: no {what} column; looked for {names}. Set wifi.data.{what} in the config.")
    return found


def is_dropped(col: str, patterns: list[str]) -> bool:
    """A pattern ending in '.' drops a whole protocol layer prefix (e.g. 'ip.'); otherwise it must match exactly."""
    return any(col.startswith(p) if p.endswith(".") else col == p for p in patterns)


def read_capture(path: Path, d: dict) -> pl.DataFrame:
    """One capture as text columns, in frame order. Each class is evenly thinned over time to at most
    wifi.data.max_rows_per_class frames, so the large normal traffic shrinks and small attacks keep every frame."""
    lazy = pl.scan_csv(path, infer_schema=False)
    columns = lazy.collect_schema().names()
    label = first_present(columns, d["label"], "label", path)
    keep = [c for c in columns if c == label or not is_dropped(c, d["drop"])]
    counts = dict(lazy.group_by(label).agg(pl.len()).collect().rows())
    strides = {k: max(1, math.ceil(n / d["max_rows_per_class"])) for k, n in counts.items() if k is not None}
    stride = pl.col(label).replace_strict(strides, default=1, return_dtype=pl.UInt32)
    df = lazy.select(keep).with_row_index("_row").filter(pl.col("_row") % stride == 0).collect()
    return df.rename({label: "_label"}).with_columns(pl.lit(path.stem).alias("_capture"))


def assign_splits(df: pl.DataFrame, split: list[float], gap: float) -> pl.DataFrame:
    """_split per row: each (capture, class) group cut in frame order; rows inside the gaps get null and are dropped."""
    a, b = split[0], split[0] + split[1]
    pos = (pl.col("_row").rank("ordinal").over("_capture", "_label") - 1) / pl.len().over("_capture", "_label")
    part = (pl.when(pos < a - gap).then(pl.lit("train"))
              .when((pos >= a + gap) & (pos < b - gap)).then(pl.lit("val"))
              .when(pos >= b + gap).then(pl.lit("test")))
    return df.with_columns(part.alias("_split")).filter(pl.col("_split").is_not_null())


def as_number(s: pl.Series) -> pl.Series:
    """Wireshark text to numbers: hex (0x...), decimals, True/False; multi-valued fields keep their first value."""
    t = pl.col("t")
    hexv = t.str.strip_prefix("0x").str.to_integer(base=16, strict=False).cast(pl.Float64)
    expr = (pl.when(t.str.starts_with("0x")).then(hexv)
              .when(t == "true").then(pl.lit(1.0)).when(t == "false").then(pl.lit(0.0))
              .otherwise(t.cast(pl.Float64, strict=False)))
    text = s.cast(pl.String).str.split(",").list.first().str.strip_chars().str.to_lowercase()
    return pl.DataFrame({"t": text}).select(expr.alias(s.name)).to_series()


@dataclass
class Featurizer:
    """Columns to numbers, fitted on training rows: numeric columns (+ a 'present' flag when sometimes empty),
    one-hot for low-cardinality text columns, then signed log1p, standardize and clip."""

    numeric: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    categories: dict[str, list[str]] = field(default_factory=dict)
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    clip: float = 5.0

    @classmethod
    def fit(cls, train: pl.DataFrame, max_categories: int, numeric_share: float = 0.98, clip: float = 5.0) -> "Featurizer":
        f = cls(clip=clip)
        for c in (c for c in train.columns if c not in INTERNAL):
            s = train[c]
            present = s.drop_nulls()
            if present.n_unique() <= 1 and s.null_count() in (0, len(s)):
                continue  # constant or always empty: nothing to learn
            num = as_number(present)
            if len(present) and num.null_count() <= (1 - numeric_share) * len(present):
                f.numeric.append(c)
                if s.null_count():
                    f.flags.append(c)
            else:
                top = present.value_counts(sort=True).head(max_categories)[c].to_list()
                if len(top) > 1 or s.null_count():
                    f.categories[c] = [str(x) for x in top]
        X = f._raw(train)
        f.mean, f.std = X.mean(axis=0), X.std(axis=0)
        f.std[f.std < 1e-6] = 1.0
        return f

    def names(self) -> list[str]:
        return (self.numeric + [f"{c}?present" for c in self.flags]
                + [f"{c}={v}" for c, vals in self.categories.items() for v in [*vals, "<other>"]])

    def _raw(self, df: pl.DataFrame) -> np.ndarray:
        parts = []
        for c in self.numeric:
            x = as_number(df[c]).to_numpy().astype(np.float64) if c in df.columns else np.full(df.height, np.nan)
            parts.append(compress(np.nan_to_num(x, nan=0.0), True).astype(np.float32))
        for c in self.flags:
            parts.append((df[c].is_not_null().to_numpy() if c in df.columns else np.zeros(df.height, bool)).astype(np.float32))
        for c, vals in self.categories.items():
            col = df[c].cast(pl.String).to_numpy() if c in df.columns else np.full(df.height, None, object)
            known = np.zeros(df.height, bool)
            for v in vals:
                hit = col == v
                known |= hit
                parts.append(hit.astype(np.float32))
            parts.append((~known).astype(np.float32))
        return np.stack(parts, axis=1) if parts else np.zeros((df.height, 0), np.float32)

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        X = (self._raw(df) - self.mean) / self.std
        return np.clip(X, -self.clip, self.clip, out=X).astype(np.float32)


@dataclass
class WifiData:
    X: dict[str, np.ndarray]
    y: dict[str, np.ndarray]          # class index; classes[0] is normal traffic
    classes: list[str]
    features: list[str]
    featurizer: Featurizer
    capture: dict[str, np.ndarray]    # capture name per row
    row: dict[str, np.ndarray]        # frame position in its capture (for the time-order checks)


def load_frames(cfg: dict, files: list[Path] | None = None) -> pl.DataFrame:
    d = cfg["wifi"]["data"]
    frames = [read_capture(p, d) for p in (files or captures(cfg))]
    df = pl.concat(frames, how="diagonal_relaxed")
    return assign_splits(df.filter(pl.col("_label").is_not_null()), d["split"], d["gap"])


def class_list(df: pl.DataFrame, normal: list[str], min_rows: int) -> list[str]:
    counts = df.filter(pl.col("_split") == "train").group_by("_label").agg(pl.len().alias("n"))
    labels = counts.filter(pl.col("n") >= min_rows).sort("n", descending=True)["_label"].to_list()
    norm = next((x for x in labels if x in normal or x.lower() in {n.lower() for n in normal}), None)
    if norm is None:
        raise ValueError(f"No normal-traffic label among {labels}; set wifi.data.normal in the config")
    return [norm] + sorted(x for x in labels if x != norm)


def build(cfg: dict, df: pl.DataFrame | None = None, exclude: str | None = None) -> WifiData:
    """Arrays for the three splits. exclude: an attack class left out of training and validation (unseen test)."""
    d = cfg["wifi"]["data"]
    df = load_frames(cfg) if df is None else df
    classes = class_list(df, d["normal"], d["min_class_rows"])
    df = df.filter(pl.col("_label").is_in(classes))
    fit_rows = df.filter((pl.col("_split") == "train") & (pl.col("_label") != (exclude or "")))
    feat = Featurizer.fit(fit_rows, d["max_categories"], clip=d["clip"])
    index = {c: i for i, c in enumerate(classes)}
    X, y, cap, row = {}, {}, {}, {}
    for s in SPLITS:
        part = df.filter(pl.col("_split") == s)
        if exclude and s != "test":
            part = part.filter(pl.col("_label") != exclude)
        X[s] = feat.transform(part)
        y[s] = part["_label"].replace_strict(index, return_dtype=pl.Int64).to_numpy()
        cap[s], row[s] = part["_capture"].to_numpy(), part["_row"].to_numpy()
    return WifiData(X, y, classes, feat.names(), feat, cap, row)


def describe(cfg: dict) -> None:
    files = captures(cfg)
    d = cfg["wifi"]["data"]
    print(f"{len(files)} captures in {files[0].parent}")
    for p in files:
        cols = pl.scan_csv(p, infer_schema=False).collect_schema().names()
        n = pl.scan_csv(p, infer_schema=False).select(pl.len()).collect().item()
        dropped = [c for c in cols if is_dropped(c, d["drop"])]
        label = next((x for x in d["label"] if x in cols), None)
        labels = (pl.scan_csv(p, infer_schema=False).group_by(label).agg(pl.len()).collect().sort("len", descending=True)
                  .head(6).rows() if label else "no label column")
        print(f"- {p.name}: {n:,} frames, {p.stat().st_size / 2**20:.1f} MB, {len(cols)} columns "
              f"({len(dropped)} dropped as identifiers), labels {labels}")
    df = load_frames(cfg, files)
    print(df.group_by("_split", "_label").agg(pl.len()).sort("_split", "_label"))


if __name__ == "__main__":
    from utils.config import load_config

    describe(load_config())
