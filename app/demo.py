"""WP6: the ZeroDrift demo. Pick a test or challenge file, or paste an EMBER2024 feature record, and see the decision.

    python -m app.demo                          # checkpoint "zerodrift" of data.file_type, at http://127.0.0.1:7860
    python -m app.demo --run old_window --port 7861
    python -m app.demo --share                  # temporary public link, e.g. for the presentation

Needs the arrays from scripts/download_data.py and a checkpoint in checkpoints/<file_type>/. The map comes from
results/embedding_map/<file_type>/<run>.csv (python -m eval.embeddings); without it the demo still runs, without the map.

Safety: the demo reads feature vectors and feature records only. It never accepts or opens a program file.
"""
import argparse
import json
import zipfile
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch

from data.dataset import load_split
from eval.embeddings import load_embeddings, nearest, run_config
from eval.plots import AQUA, BLUE, INK, MUTED, ORANGE, STYLE
from models.checkpoint import checkpoint_path, load_checkpoint
from utils.config import REPO_ROOT, apply_overrides, load_config

KINDS = ("any file", "malware", "clean files", "caught malware", "missed malware", "false alarms")
NEIGHBOURS = 8
REFERENCE = 20_000      # training files to compare with when there is no map
MAX_RECORD = 5_000_000  # characters accepted in the record box
PERIODS = (("training", "train_weeks"), ("validation", "val_weeks"), ("test", "test_weeks"))


@dataclass
class Result:
    """Everything the page shows about one file."""

    logit: float
    probability: float
    flagged: bool
    neighbours: pl.DataFrame
    position: tuple[float, float] | None


def sigmoid(x: float) -> float:
    return float(1 / (1 + np.exp(-x)))


class Detector:
    """The checkpoint, its threshold, the test and challenge files, and the training files to compare with."""

    def __init__(self, cfg: dict, run: str = "zerodrift"):
        self.run = run
        self.model, self.scaler, ckpt = load_checkpoint(checkpoint_path(cfg, run))
        self.cfg = run_config(cfg, ckpt)
        self.threshold = float(ckpt["threshold"])
        self.file_type = self.cfg["data"]["file_type"]
        emb, _, _ = load_embeddings(cfg, run)
        self.splits = {s: load_split(self.cfg, s) for s in ("test", "challenge")}
        self.logits = {s: emb[s]["logit"] for s in self.splits}
        self.z = {s: emb[s]["z"] for s in self.splits}

        train = load_split(self.cfg, "train")
        map_path = REPO_ROOT / cfg["paths"]["results"] / "embedding_map" / self.file_type / f"{run}.csv"
        if map_path.exists():
            self.map = pl.read_csv(map_path, schema_overrides={"family": pl.String})
            rows = self.map.filter(pl.col("split") == "train")["row"].to_numpy()
        else:
            self.map = None
            rows = np.sort(np.random.default_rng(self.cfg["seed"]).choice(len(train.y), min(len(train.y), REFERENCE), replace=False))
        self.ref_rows = rows
        self.ref_z = emb["train"]["z"][rows]
        self.ref_meta = train.meta[rows].select("sha256", "label", "family", "week")
        self.ref_xy = self.map.filter(pl.col("split") == "train").select("x", "y").to_numpy() if self.map is not None else None
        self.tags = self._load_tags()

    def _load_tags(self) -> pl.DataFrame | None:
        path = REPO_ROOT / self.cfg["paths"]["processed"] / self.file_type / "tags_challenge.parquet"
        return pl.read_parquet(path) if path.exists() else None

    def candidates(self, split: str, kind: str) -> np.ndarray:
        """Rows of a split that match one of KINDS, judged at the validation threshold."""
        y, flagged = self.splits[split].y, self.logits[split] > self.threshold
        masks = {
            "any file": np.ones_like(flagged), "malware": y == 1, "clean files": y == 0, "caught malware": (y == 1) & flagged,
            "missed malware": (y == 1) & ~flagged, "false alarms": (y == 0) & flagged,
        }
        if kind not in masks:
            raise ValueError(f"kind must be one of {KINDS}")
        return np.flatnonzero(masks[kind])

    def explain(self, logit: float, z: np.ndarray, position: tuple[float, float] | None = None) -> Result:
        """The decision, the nearest training files, and a place on the map."""
        idx, sim = nearest(self.ref_z, z[None, :], NEIGHBOURS)
        idx, sim = idx[0], sim[0]
        neighbours = self.ref_meta[idx].select(
            pl.Series("similarity", sim.astype(np.float64)).round(4),
            pl.when(pl.col("label") == 1).then(pl.lit("malware")).otherwise(pl.lit("clean")).alias("label"),
            pl.col("family").fill_null("-"),
            pl.col("week"),
            pl.col("sha256").str.slice(0, 16).alias("sha256 (start)"),
        )
        if position is None and self.ref_xy is not None:
            weights = np.clip(sim, 1e-3, None)  # placed among its nearest training files
            position = tuple((self.ref_xy[idx] * weights[:, None]).sum(axis=0) / weights.sum())
        return Result(float(logit), sigmoid(logit), bool(logit > self.threshold), neighbours, position)

    def explain_row(self, split: str, row: int) -> Result:
        n = len(self.splits[split].y)
        if not 0 <= row < n:
            raise ValueError(f"Row must be between 0 and {n - 1}")
        position = None
        if self.map is not None:
            hit = self.map.filter((pl.col("split") == split) & (pl.col("row") == row))
            if len(hit):
                position = (hit["x"][0], hit["y"][0])
        return self.explain(self.logits[split][row], self.z[split][row], position)

    @torch.no_grad()
    def score_features(self, x: np.ndarray) -> Result:
        """Score one raw feature vector of the same length as the training data."""
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        if x.shape[1] != len(self.scaler.mean):
            raise ValueError(f"Expected {len(self.scaler.mean)} features, got {x.shape[1]}")
        if not np.isfinite(x).all():
            raise ValueError("The features contain NaN or infinite values")
        logit, z = self.model(torch.from_numpy(self.scaler.transform(x)))
        return self.explain(float(logit[0]), z[0].numpy())

    def score_record(self, text: str) -> tuple[Result, dict]:
        """Score one EMBER2024 raw feature record (one JSON line of the dataset), using the official extractor."""
        if len(text) > MAX_RECORD:
            raise ValueError("The record is too long")
        try:
            record = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Not valid JSON: {e.msg} (line {e.lineno})") from None
        if not isinstance(record, dict) or "general" not in record:
            raise ValueError("Paste one EMBER2024 feature record: a JSON object with keys such as general, header and section")
        from thrember import PEFeatureExtractor

        return self.score_features(PEFeatureExtractor().process_raw_features(record)), record

    def example_record(self) -> str:
        """One challenge record of this file type, read from the downloaded challenge archive."""
        path = REPO_ROOT / self.cfg["paths"]["data_root"] / "challenge.zip"
        if not path.exists():
            raise FileNotFoundError("data/raw/challenge.zip is missing. Run python -m scripts.download_data")
        with zipfile.ZipFile(path) as zf:
            for member in sorted(n for n in zf.namelist() if n.endswith(".jsonl")):
                with zf.open(member) as lines:
                    for line in lines:
                        if json.loads(line)["file_type"] == self.file_type:
                            return line.decode()
        raise ValueError(f"No {self.file_type} record in the challenge archive")

    def period(self, week: int) -> str:
        d = self.cfg["data"]
        return next((f"{name} weeks" for name, key in PERIODS if d[key][0] <= week <= d[key][1]), "outside our weeks")


def summary_line(cfg: dict, run: str, file_type: str) -> str:
    """Test results of the run, from results/zerodrift.csv, when they are there."""
    path = REPO_ROOT / cfg["paths"]["results"] / "zerodrift.csv"
    if not path.exists():
        return ""
    rows = pl.read_csv(path).filter((pl.col("run") == run) & (pl.col("file_type") == file_type))
    if not len(rows):
        return ""
    r = rows.row(-1, named=True)
    return (f"On the test weeks this model catches **{100 * r['test_tpr_at_1fpr']:.1f}%** of malware at 1% false alarms, "
            f"and **{100 * r['challenge_detection']:.1f}%** of the challenge set.")


def verdict(det: Detector, res: Result, split: str | None = None, row: int | None = None, record: dict | None = None) -> str:
    """The decision in words, with the truth when it is known."""
    head = "## Flagged as malware" if res.flagged else "## Not flagged"
    lines = [head, f"Malware probability **{100 * res.probability:.1f}%**. A file is flagged above "
             f"**{100 * sigmoid(det.threshold):.1f}%**, the level that gives 1% false alarms on the validation weeks."]
    if split is not None:
        meta = det.splits[split].meta.row(row, named=True)
        truth = "malware" if meta["label"] == 1 else "clean"
        family = f", family **{meta['family']}**" if meta.get("family") else ""
        lines.append(f"**Truth:** {truth}{family}. First seen in week {meta['week']} ({det.period(meta['week'])}). "
                     f"{split.capitalize()} file, row {row}.")
        if meta["label"] == 1:
            lines.append("**Result:** caught." if res.flagged else "**Result:** missed. The model takes this malware for a clean file.")
        else:
            lines.append("**Result:** false alarm." if res.flagged else "**Result:** correctly left alone.")
        if split == "challenge" and det.tags is not None:
            tag = det.tags.filter(pl.col("sha256") == meta["sha256"])
            if len(tag):
                t = tag.row(0, named=True)
                lines.append(f"No antivirus product detected it when it was first scanned. Today {t['av_detected']} of "
                             f"{t['av_engines']} engines do{'; it is digitally signed' if t['signed'] else ''}.")
        lines.append(f"`sha256 {meta['sha256']}`")
    elif record is not None:
        lines.append(f"Pasted record, file type {record.get('file_type', 'unknown')}.")
        if record.get("file_type") not in (None, det.file_type):
            lines.append(f"**Note:** this model was trained on {det.file_type} files only.")
        if record.get("label") in (0, 1):
            family = f", family **{record['family']}**" if record.get("family") else ""
            lines.append(f"**Truth in the record:** {'malware' if record['label'] == 1 else 'clean'}{family}.")
    share = (res.neighbours["label"] == "malware").mean()
    lines.append(f"Of its {len(res.neighbours)} nearest training files, **{100 * share:.0f}%** are malware.")
    return "\n\n".join(lines)


def map_figure(det: Detector, res: Result) -> plt.Figure | None:
    """The training files on the UMAP map, and where this file lands."""
    if det.map is None or res.position is None:
        return None
    train = det.map.filter(pl.col("split") == "train")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 4.6))
        for label, color, name in ((0, AQUA, "Clean training files"), (1, BLUE, "Malware training files")):
            part = train.filter(pl.col("label") == label)
            ax.scatter(part["x"], part["y"], s=2, lw=0, color=color, alpha=0.35, label=name, rasterized=True)
        ax.scatter(*res.position, s=260, marker="*", color=ORANGE if res.flagged else INK, ec="white", lw=1.2, zorder=5,
                   label="This file (flagged)" if res.flagged else "This file (not flagged)")
        ax.set(xticks=[], yticks=[])  # the title is the label of the Gradio plot
        ax.grid(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=3, fontsize=8, labelcolor=MUTED)  # below the map
        for handle in ax.get_legend().legend_handles[:2]:
            handle.set_alpha(1)
            handle.set_sizes([30])
        fig.tight_layout()
    return fig


def neighbour_table(res: Result):
    """The nearest training files as a pandas table for Gradio. Built from plain
    lists, because polars' to_pandas() needs pyarrow."""
    import pandas as pd

    return pd.DataFrame(res.neighbours.to_dict(as_series=False))


def build_ui(det: Detector, summary: str = ""):
    """The Gradio page. Returned unlaunched, so it can be tested."""
    import gradio as gr

    def outputs(res: Result, text: str):
        label = {"malware": res.probability, "clean": 1 - res.probability}
        return text, label, map_figure(det, res), neighbour_table(res)

    def show(split: str, row):
        try:
            row = int(row)
            res = det.explain_row(split, row)
        except (TypeError, ValueError) as e:
            raise gr.Error(str(e)) from None
        return outputs(res, verdict(det, res, split=split, row=row))

    def random_file(split: str, kind: str):
        rows = det.candidates(split, kind)
        if not len(rows):
            raise gr.Error(f"No {kind} in the {split} files")
        row = int(np.random.default_rng().choice(rows))
        return (row, *show(split, row))

    def paste(text: str):
        try:
            res, record = det.score_record(text or "")
        except (ValueError, KeyError, TypeError) as e:
            raise gr.Error(str(e)) from None
        return outputs(res, verdict(det, res, record=record))

    def example():
        try:
            return det.example_record()
        except (FileNotFoundError, ValueError) as e:
            raise gr.Error(str(e)) from None

    counts = {s: len(det.splits[s].y) for s in det.splits}
    with gr.Blocks(title="ZeroDrift demo", analytics_enabled=False) as ui:
        gr.Markdown(
            f"# ZeroDrift: does this program look like malware?\n"
            f"Model `{det.run}` on {det.file_type} files. {summary}\n\n"
            "Every file is a list of 2,568 numbers extracted from a Windows program. No program is opened or run here."
        )
        with gr.Row():
            with gr.Column(scale=2):
                with gr.Tab("Pick a file"):
                    split = gr.Radio(["challenge", "test"], value="challenge", label="Files",
                                     info=f"challenge: {counts['challenge']:,} malware files no antivirus caught at first; "
                                          f"test: {counts['test']:,} files from the 12 newest weeks")
                    kind = gr.Dropdown(list(KINDS), value="any file", label="Kind of file")
                    pick = gr.Button("Random file", variant="primary")
                    row = gr.Number(label="Row in the split", value=0, precision=0, minimum=0)
                    show_row = gr.Button("Show this row")
                with gr.Tab("Paste a feature record"):
                    record = gr.Textbox(label="One EMBER2024 feature record (JSON)", lines=12, max_lines=12)
                    with gr.Row():
                        load = gr.Button("Load a challenge example")
                        score = gr.Button("Score it", variant="primary")
            with gr.Column(scale=3):
                text = gr.Markdown("Pick a file to start.")
                probability = gr.Label(label="ZeroDrift says", num_top_classes=2)
        with gr.Row():
            figure = gr.Plot(label="Where the file lands among the training files (UMAP map of the embedding)")
            table = gr.Dataframe(label=f"The {NEIGHBOURS} most similar training files", interactive=False)
        results = [text, probability, figure, table]
        pick.click(random_file, [split, kind], [row, *results])
        show_row.click(show, [split, row], results)
        load.click(example, None, record)
        score.click(paste, record, results)
    return ui


def main() -> None:
    parser = argparse.ArgumentParser(description="ZeroDrift demo app")
    parser.add_argument("--run", default="zerodrift", help="checkpoint name in checkpoints/<file_type>/")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="also make a temporary public link")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="change settings, e.g. data.file_type=Win64")
    args = parser.parse_args()

    cfg = apply_overrides(load_config(), args.set)
    det = Detector(cfg, args.run)
    build_ui(det, summary_line(cfg, args.run, det.file_type)).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
