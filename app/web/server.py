"""WP6, option 2: the ZeroDrift web app. A FastAPI server and one page of HTML, CSS and plain JavaScript.

    python -m app.web.server                        # http://127.0.0.1:8000
    python -m app.web.server --port 8080 --host 0.0.0.0

The page has five tabs: the live demo, the results, drift over a year, the challenge set, and the project.
The demo opens with four example files, shows the verdict of ZeroDrift and of LightGBM, an interactive map
(zoom, pan, hover, click a test or challenge dot to open it) with three layers, and a slider that shows what
allowing more false alarms would change.

It reuses the model and data code of app/demo.py. Safety: it reads feature vectors and feature records only,
never a program file, and it listens on this computer only unless --host says otherwise.
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel

from app.demo import Detector, Result, sigmoid
from data.dataset import load_split
from eval.embeddings import load_embeddings
from eval.error_analysis import saved_scores
from eval.evaluate import rates, threshold_at_fpr
from utils.config import REPO_ROOT, apply_overrides, load_config

STATIC = Path(__file__).parent / "static"
SEARCH_LIMIT = 50
MAP_FAMILIES = 8


class Record(BaseModel):
    text: str


def latest_row(path: Path, run: str, file_type: str) -> dict | None:
    if not path.exists():
        return None
    rows = pl.read_csv(path).filter((pl.col("run") == run) & (pl.col("file_type") == file_type))
    return rows.row(-1, named=True) if len(rows) else None


class WebDetector:
    """The demo's Detector, plus what the page needs: LightGBM scores, example files, search and the what-if curve."""

    def __init__(self, cfg: dict, run: str = "zerodrift", compare: str = "lgbm"):
        self.det = det = Detector(cfg, run)
        self.cfg, self.run, self.compare = cfg, run, compare
        emb, _, _ = load_embeddings(cfg, run)
        val = load_split(det.cfg, "val")
        self.val_benign = emb["val"]["logit"][val.y == 0]
        self.lgbm = saved_scores(det.cfg, compare, {s: load_split(det.cfg, s).meta for s in ("val", "test", "challenge")})
        if self.lgbm is not None:
            self.lgbm_threshold = threshold_at_fpr(self.lgbm["val"][val.y == 0], cfg["eval"]["threshold_fpr"])

    # ---- files ----
    def file(self, split: str, row: int) -> dict:
        res = self.det.explain_row(split, row)
        meta = self.det.splits[split].meta.row(row, named=True)
        out = self._result(res, truth=int(meta["label"]))
        out.update(split=split, row=row, sha256=meta["sha256"], family=meta["family"], week=int(meta["week"]),
                   period=self.det.period(meta["week"]))
        if self.lgbm is not None:
            score = float(self.lgbm[split][row])
            out["lgbm"] = {"name": "LightGBM", "probability": score, "flagged": bool(score > self.lgbm_threshold)}
        if split == "challenge" and self.det.tags is not None:
            tag = self.det.tags.filter(pl.col("sha256") == meta["sha256"])
            if len(tag):
                t = tag.row(0, named=True)
                out["antivirus"] = {"detected": int(t["av_detected"]), "engines": int(t["av_engines"]), "signed": bool(t["signed"])}
        return out

    def record(self, text: str) -> dict:
        res, record = self.det.score_record(text)
        truth = int(record["label"]) if record.get("label") in (0, 1) else None
        out = self._result(res, truth)
        out.update(split=None, row=None, sha256=str(record.get("sha256", "")), family=record.get("family"),
                   week=None, period="pasted record", file_type=record.get("file_type"))
        return out

    def _result(self, res: Result, truth: int | None) -> dict:
        neighbours = res.neighbours.to_dicts()
        malware = sum(n["label"] == "malware" for n in neighbours)
        if truth is None:
            outcome = "scored"
        elif truth == 1:
            outcome = "caught" if res.flagged else "missed"
        else:
            outcome = "false alarm" if res.flagged else "correct"
        return {
            "probability": res.probability, "logit": res.logit, "flagged": res.flagged, "truth": truth, "outcome": outcome,
            "threshold": sigmoid(self.det.threshold), "neighbours": neighbours, "malware_neighbours": malware,
            "position": list(res.position) if res.position is not None else None,
        }

    def random(self, split: str, kind: str) -> dict:
        rows = self.det.candidates(split, kind)
        if not len(rows):
            split = next(s for s in self.det.splits if s != split)  # no clean files in the challenge set
            rows = self.det.candidates(split, kind)
        if not len(rows):
            raise ValueError(f"No {kind} in any split")
        return self.file(split, int(np.random.default_rng().choice(rows)))

    def search(self, query: str) -> list[dict]:
        q = (query or "").strip().lower()
        if len(q) < 3:
            return []
        found = []
        for split in ("challenge", "test"):
            meta = self.det.splits[split].meta.with_row_index("row")
            by_sha = pl.col("sha256").str.starts_with(q) if len(q) >= 4 else pl.lit(False)
            for r in meta.filter(by_sha | (pl.col("family").str.to_lowercase() == q)).head(SEARCH_LIMIT - len(found)).iter_rows(named=True):
                found.append({"split": split, "row": int(r["row"]), "sha256": r["sha256"], "family": r["family"], "label": int(r["label"])})
        return found

    def stories(self) -> list[dict]:
        """Four example files picked by rule, so they stay right if the model changes."""
        d, out = self.det, []
        logits, y = d.logits["challenge"], d.splits["challenge"].y
        named = d.splits["challenge"].meta["family"].is_not_null().to_numpy()
        missed = np.flatnonzero((y == 1) & (logits <= d.threshold))
        caught_named = np.flatnonzero((y == 1) & (logits > d.threshold) & named)
        if len(missed):
            out.append({"title": "The worst miss", "tone": "miss", "split": "challenge", "row": int(missed[np.argmin(logits[missed])]),
                        "text": "Looks exactly like clean files"})
            out.append({"title": "A near miss", "tone": "warn", "split": "challenge", "row": int(missed[np.argmax(logits[missed])]),
                        "text": "Just under the threshold"})
        if len(caught_named):
            out.append({"title": "Evasive, but caught", "tone": "catch", "split": "challenge",
                        "row": int(caught_named[np.argmax(logits[caught_named])]), "text": "No antivirus saw it at first"})
        test_logits, test_y = d.logits["test"], d.splits["test"].y
        alarms = np.flatnonzero((test_y == 0) & (test_logits > d.threshold))
        if len(alarms):
            out.append({"title": "A false alarm", "tone": "alarm", "split": "test", "row": int(alarms[np.argmax(test_logits[alarms])]),
                        "text": "A clean file the model flags"})
        for s in out:
            s["probability"] = sigmoid(d.logits[s["split"]][s["row"]])
            s["family"] = d.splits[s["split"]].meta["family"][s["row"]]
        return out

    # ---- what if ----
    def whatif(self, fpr: float, split: str | None = None, row: int | None = None) -> dict:
        fpr = float(np.clip(fpr, 0.001, 0.2))
        t = threshold_at_fpr(self.val_benign, fpr)
        test = self.det.splits["test"]
        r = rates(test.y, self.det.logits["test"], t)
        out = {"fpr": fpr, "threshold": sigmoid(t), "test_tpr": r["tpr"], "test_fpr": r["fpr"],
               "challenge_detection": float((self.det.logits["challenge"] > t).mean())}
        if split in self.det.splits and row is not None and 0 <= row < len(self.det.splits[split].y):
            out["file_flagged"] = bool(self.det.logits[split][row] > t)
        return out

    # ---- map and summary ----
    def map_points(self) -> dict | None:
        m = self.det.map
        if m is None:
            return None
        train = m.filter(pl.col("split") == "train")
        groups = [g for g in train["group"].unique(maintain_order=True) if g not in ("benign", "other malware")][:MAP_FAMILIES]
        group_index = {g: i for i, g in enumerate(groups)}

        def columns(part: pl.DataFrame) -> dict:
            return {"x": part["x"].round(3).to_list(), "y": part["y"].round(3).to_list(), "label": part["label"].to_list(),
                    "row": part["row"].to_list(), "week": part["week"].to_list(), "family": part["family"].to_list()}

        return {
            "families": groups,
            "train": {**columns(train), "group": [group_index.get(g, -1) for g in train["group"]]},
            "test": {**columns(m.filter(pl.col("split") == "test")), "flagged": m.filter(pl.col("split") == "test")["flagged"].to_list()},
            "challenge": {**columns(m.filter(pl.col("split") == "challenge")),
                          "flagged": m.filter(pl.col("split") == "challenge")["flagged"].to_list()},
        }

    def info(self) -> dict:
        d, results = self.det, REPO_ROOT / self.cfg["paths"]["results"]
        table = []
        for file_type in ("Dot_Net", "Win64"):
            for run, name, path in ((self.run, "ZeroDrift", "zerodrift.csv"), (self.compare, "LightGBM", "baselines.csv")):
                row = latest_row(results / path, run, file_type)
                if row:
                    table.append({"file_type": file_type, "model": name, **{k: row[k] for k in (
                        "test_tpr_at_1fpr", "test_tpr_at_01fpr", "test_roc_auc", "test_fpr", "challenge_detection")}})
        return {
            "run": self.run, "file_type": d.file_type, "threshold": sigmoid(d.threshold),
            "counts": {s: len(d.splits[s].y) for s in d.splits}, "has_map": d.map is not None, "has_lgbm": self.lgbm is not None,
            "results": table, "stories": self.stories(),
            "error_analysis": latest_row(results / "error_analysis.csv", self.run, d.file_type),
            "figures": sorted(p.name for p in (REPO_ROOT / self.cfg["paths"]["figures"]).glob("*.png")),
        }


def create_app(web: WebDetector):
    """The FastAPI app. Kept separate from main() so tests can call it without a server."""
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="ZeroDrift", docs_url="/api/docs", redoc_url=None)

    def safe(fn, *args):
        try:
            return fn(*args)
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from None

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/info")
    def info():
        return web.info()

    @app.get("/api/map")
    def map_points():
        return web.map_points()

    @app.get("/api/file/{split}/{row}")
    def file(split: str, row: int):
        if split not in web.det.splits:
            raise HTTPException(status_code=404, detail="split must be test or challenge")
        return safe(web.file, split, row)

    @app.get("/api/random")
    def random(split: str = "challenge", kind: str = "any file"):
        if split not in web.det.splits:
            raise HTTPException(status_code=404, detail="split must be test or challenge")
        return safe(web.random, split, kind)

    @app.get("/api/search")
    def search(q: str = Query("", max_length=80)):
        return web.search(q)

    @app.get("/api/whatif")
    def whatif(fpr: float = 0.01, split: str | None = None, row: int | None = None):
        return web.whatif(fpr, split, row)

    @app.post("/api/record")
    def record(body: Record):
        return safe(web.record, body.text)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    figures = REPO_ROOT / web.cfg["paths"]["figures"]
    if figures.exists():
        app.mount("/figures", StaticFiles(directory=figures), name="figures")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="ZeroDrift web app (FastAPI)")
    parser.add_argument("--run", default="zerodrift", help="checkpoint name in checkpoints/<file_type>/")
    parser.add_argument("--compare", default="lgbm", help="run with saved scores to show next to ZeroDrift")
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="change settings, e.g. data.file_type=Win64")
    args = parser.parse_args()

    import uvicorn

    cfg = apply_overrides(load_config(), args.set)
    web = WebDetector(cfg, args.run, args.compare)
    print(f"ZeroDrift web app on http://{args.host}:{args.port}")
    uvicorn.run(create_app(web), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
