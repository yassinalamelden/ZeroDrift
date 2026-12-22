"""WP6: the ZeroDrift website. A FastAPI server and two pages of HTML, CSS and plain JavaScript, no build step.

    python -m app.web.server                        # http://127.0.0.1:8000
    python -m app.web.server --port 8080 --host 0.0.0.0

/          the story: the problem, results, drift over a year, how models age, continual learning, the
           embedding map, where it fails, and the team. Every number comes from results/ (app/web/site_data.py).
/explorer  pick a real test or challenge file and see what ZeroDrift and LightGBM decided, its nearest
           training files, its place on the map, and what allowing more false alarms would change.
/logs      upload network logs (Zeek TSV or JSON, or a Wireshark CSV of 802.11 frames) and explore devices,
           a timeline and events, with addresses hashed (app/web/logs.py). Files in a Zeek files.log whose SHA-256
           is in the test or challenge set get ZeroDrift's verdict (WebDetector.verdict).
           Wi-Fi frames are scored by the trained Wi-Fi model when it exists (app/web/wifi_model.py). With --syslog
           the server also listens for the home router's log messages (app/web/router.py).

The design follows the team's Figma file (see docs in app/README.md). It reuses the model and data code of
app/demo.py. Safety: it reads feature vectors and feature records only, never a program file, and it listens
on this computer only unless --host says otherwise.
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel

from app.demo import KINDS, Detector, Result, sigmoid
from app.web import site_data
from app.web.logs import LogError, LogStore, UnknownUpload
from data.dataset import load_split
from eval.embeddings import load_embeddings, nearest
from eval.error_analysis import saved_scores
from eval.evaluate import rates, threshold_at_fpr
from utils.config import REPO_ROOT, apply_overrides, load_config

STATIC = Path(__file__).parent / "static"
SEARCH_LIMIT = 50
MAP_FAMILIES = 8
SAMPLES = 10  # files in the Explorer list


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
        self._by_sha: dict[str, tuple[str, int]] | None = None

    # ---- file verdicts by hash (issue #15 part 3) ----
    def verdict(self, sha256: str) -> dict | None:
        """ZeroDrift's verdict on a file of the test or challenge set, found by its SHA-256; None if it is not there."""
        if self._by_sha is None:  # built on first use: one dict over the test and challenge metadata
            index: dict[str, tuple[str, int]] = {}  # filled first, then published, so other threads never see half of it
            for split in ("test", "challenge"):
                if split in self.det.splits:
                    for row, sha in enumerate(self.det.splits[split].meta["sha256"].to_list()):
                        index.setdefault(str(sha).lower(), (split, row))
            self._by_sha = index
        found = self._by_sha.get((sha256 or "").strip().lower())
        if found is None:
            return None
        split, row = found
        meta = self.det.splits[split].meta.row(row, named=True)
        logit = float(self.det.logits[split][row])
        flagged, truth = logit > self.det.threshold, int(meta["label"])
        out = {"split": split, "row": row, "family": meta["family"], "week": int(meta["week"]), "truth": truth,
               "probability": sigmoid(logit), "threshold": sigmoid(self.det.threshold), "flagged": bool(flagged),
               "outcome": ("caught" if flagged else "missed") if truth == 1 else ("false alarm" if flagged else "correct")}
        if self.lgbm is not None:
            score = float(self.lgbm[split][row])
            out["lgbm"] = {"probability": score, "flagged": bool(score > self.lgbm_threshold)}
        return out

    # ---- files ----
    def file(self, split: str, row: int) -> dict:
        res = self.det.explain_row(split, row)
        meta = self.det.splits[split].meta.row(row, named=True)
        out = self._result(res, truth=int(meta["label"]))
        out.update(split=split, row=row, sha256=meta["sha256"], family=meta["family"], week=int(meta["week"]),
                   period=self.det.period(meta["week"]))
        if self.det.ref_xy is not None:  # where the nearest training files sit on the map
            idx, _ = nearest(self.det.ref_z, self.det.z[split][row][None, :], len(out["neighbours"]))
            out["neighbour_positions"] = self.det.ref_xy[idx[0]].round(4).tolist()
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

    def outcomes(self, split: str) -> np.ndarray:
        """caught, missed, false alarm or correct, for every file of a split, at the validation threshold."""
        y, flagged = self.det.splits[split].y, self.det.logits[split] > self.det.threshold
        return np.where(y == 1, np.where(flagged, "caught", "missed"), np.where(flagged, "false alarm", "correct"))

    def _summary(self, split: str, row: int) -> dict:
        meta = self.det.splits[split].meta.row(row, named=True)
        return {"split": split, "row": row, "sha256": meta["sha256"], "family": meta["family"], "week": int(meta["week"]),
                "truth": int(meta["label"]), "probability": sigmoid(self.det.logits[split][row]),
                "outcome": str(self.outcomes(split)[row])}

    def samples(self, kind: str = "any file", seed: int = 0, limit: int = SAMPLES) -> list[dict]:
        """A short list of real files of one kind for the Explorer, from both splits. The same seed gives the same list."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        rng = np.random.default_rng(seed)
        if kind == "any file":  # a mix that shows every outcome
            plan = [("challenge", "missed malware", 3), ("challenge", "caught malware", 2), ("test", "caught malware", 2),
                    ("test", "clean files", 2), ("test", "false alarms", 1)]
        else:
            plan = [(s, kind, limit) for s in ("challenge", "test")]
        picked = []
        for split, k, n in plan:
            rows = self.det.candidates(split, k)
            if len(rows):
                picked += [(split, int(r)) for r in rng.choice(rows, min(n, len(rows)), replace=False)]
        if kind != "any file":
            picked = [picked[i] for i in rng.permutation(len(picked))[:limit]]
        return [self._summary(s, r) for s, r in picked[:limit]]

    def hero(self) -> list[dict]:
        """Three real challenge files for the hero boxes: two that both models flag, one that only LightGBM flags."""
        logits, y = self.det.logits["challenge"], self.det.splits["challenge"].y
        named = self.det.splits["challenge"].meta["family"].is_not_null().to_numpy()
        zd = (y == 1) & (logits > self.det.threshold)
        out = []
        if self.lgbm is not None:
            lg = self.lgbm["challenge"] > self.lgbm_threshold
            both = np.flatnonzero(zd & lg & named)
            only_lgbm = np.flatnonzero(~zd & lg & (y == 1) & named)
            picks = [(both[np.argsort(-logits[both])][[0, len(both) // 2]] if len(both) > 1 else both), only_lgbm[:1]]
        else:
            both = np.flatnonzero(zd & named)
            picks = [both[np.argsort(-logits[both])][:2], np.array([], dtype=int)]
        for rows, label in zip(picks, ("FLAGGED", "LGBM ONLY")):
            for r in rows:
                f = self.file("challenge", int(r))
                f["label"] = label
                f.pop("neighbours", None)
                out.append(f)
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
                    "row": part["row"].to_list(), "week": part["week"].to_list(), "family": part["family"].to_list(),
                    "logit": part["logit"].round(2).to_list()}

        return {
            "families": groups, "threshold": self.det.threshold,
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
            "run": self.run, "file_type": d.file_type, "threshold": sigmoid(d.threshold), "threshold_logit": d.threshold,
            "counts": {s: len(d.splits[s].y) for s in d.splits}, "has_map": d.map is not None, "has_lgbm": self.lgbm is not None,
            "results": table, "stories": self.stories(),
            "error_analysis": latest_row(results / "error_analysis.csv", self.run, d.file_type),
            "figures": sorted(p.name for p in (REPO_ROOT / self.cfg["paths"]["figures"]).glob("*.png")),
        }


def create_app(web: WebDetector, router_ips: list[str] | None = None):
    """The FastAPI app. Kept separate from main() so tests can call it without a server."""
    import tempfile

    from fastapi import FastAPI, HTTPException, Query, Request
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.concurrency import run_in_threadpool
    from starlette.datastructures import UploadFile

    app = FastAPI(title="ZeroDrift", docs_url="/api/docs", redoc_url=None)

    def safe(fn, *args):
        try:
            return fn(*args)
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from None

    # The story page needs the committed results/ CSVs; the explorer only needs the checkpoint and data.
    try:
        site, site_error = site_data.build(web.cfg), None
        site["hero"] = web.hero()
        site["model"] = {"run": web.run, "file_type": web.det.file_type, "file_type_name": site_data.FILE_TYPES[web.det.file_type],
                         "threshold_logit": web.det.threshold, "threshold": sigmoid(web.det.threshold), "counts": web.info()["counts"]}
    except (FileNotFoundError, ValueError) as e:
        site, site_error = None, f"The results/ files are missing or incomplete, so the home page cannot load: {e}"
        print(site_error)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/explorer", include_in_schema=False)
    def explorer():
        return FileResponse(STATIC / "explorer.html")

    @app.get("/logs", include_in_schema=False)
    def logs_page():
        return FileResponse(STATIC / "logs.html")

    @app.get("/report.pdf", include_in_schema=False)
    def report():
        path = (REPO_ROOT / web.cfg["paths"]["figures"]).parent / "ZeroDrift_Report.pdf"
        if not path.exists():
            raise HTTPException(status_code=404, detail="The report PDF is not in this copy of the repository")
        return FileResponse(path, media_type="application/pdf")

    @app.get("/api/site")
    def site_numbers():
        if site is None:
            raise HTTPException(status_code=503, detail=site_error)
        return site

    @app.get("/api/samples")
    def samples(kind: str = "any file", seed: int = Query(0, ge=0, le=2**31)):
        return safe(web.samples, kind, seed)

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

    # ---- issue #15: the log viewer. Uploads live in memory only; files are deleted once read.
    from app.web.wifi_model import WifiScorer

    logs = app.state.logs = LogStore(web.cfg, REPO_ROOT, lookup=web.verdict, scorer=WifiScorer.load(web.cfg, REPO_ROOT))

    def logs_call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except LogError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        except UnknownUpload as e:
            raise HTTPException(status_code=404, detail=e.args[0]) from None

    def too_large():
        return HTTPException(status_code=413, detail=f"The upload is over {logs.v['max_upload_mb']} MB. "
                                                     "Cut the log to a shorter time range.")

    @app.post("/api/logs")
    async def logs_upload(request: Request):
        size = request.headers.get("content-length")
        if size and size.isdigit() and int(size) > logs.max_bytes + 64 * 1024:  # refuse before reading the body
            raise too_large()
        form = await request.form(max_files=logs.v["max_files"], max_fields=5)
        uploads = [f for f in form.getlist("files") if isinstance(f, UploadFile)]
        saved, total = [], 0
        try:
            for up in uploads:
                tmp = tempfile.NamedTemporaryFile(prefix="zd-log-", delete=False)
                saved.append((Path(up.filename or "log").name, Path(tmp.name)))
                with tmp:
                    while chunk := await up.read(1024 * 1024):
                        total += len(chunk)
                        if total > logs.max_bytes:
                            raise too_large()
                        tmp.write(chunk)
            return await run_in_threadpool(logs_call, logs.add, saved)
        finally:
            await form.close()
            for _, path in saved:
                path.unlink(missing_ok=True)

    # ---- the live router feed (app/web/router.py): only when the server was started with --syslog
    feed = None
    if router_ips:
        from app.web.router import RouterFeed

        feed = RouterFeed(web.cfg["wifi"]["router"], logs.hasher(), router_ips)
        feed.start()
        print(f"Router feed: listening on UDP {feed.port}; accepting messages from {len(feed.allow)} address(es)")
    app.state.router = feed

    @app.get("/api/logs/live/status")
    def live_status():
        return feed.status() if feed is not None else {"enabled": False}

    @app.post("/api/logs/live")
    def live_open():
        if feed is None:
            raise HTTPException(status_code=404, detail="The router feed is off. Start the server with "
                                                        "--syslog --router-ip <your router's address>.")
        return logs_call(logs.add_live, feed)

    @app.get("/api/logs/samples")
    def logs_samples():
        return logs.samples()

    @app.post("/api/logs/samples/{name}")
    def logs_sample(name: str):
        return logs_call(logs.add_sample, name)

    @app.get("/api/logs/{uid}/events")
    def logs_events(uid: str, device: str | None = None, protocol: str | None = None, event_type: str | None = None,
                    log: str | None = None, conn: str | None = Query(None, description="Zeek uid: related records"),
                    alert: bool = False, q: str | None = Query(None, max_length=80), start: float | None = None,
                    end: float | None = None, offset: int = 0, limit: int = 100):
        return logs_call(logs.events, uid, device=device, protocol=protocol, event_type=event_type, log=log,
                         uid_filter=conn, alert=alert, q=q, start=start, end=end, offset=offset, limit=limit)

    @app.get("/api/logs/{uid}/timeline")
    def logs_timeline(uid: str, buckets: int | None = None):
        return logs_call(logs.timeline, uid, buckets)

    @app.get("/api/logs/{uid}/files")
    def logs_files(uid: str):
        return logs_call(logs.files, uid)

    @app.get("/api/logs/{uid}/summary")
    def logs_summary(uid: str):
        return logs_call(logs.summary, uid)

    @app.delete("/api/logs/{uid}")
    def logs_delete(uid: str):
        logs_call(logs.delete, uid)
        return {"deleted": uid}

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
    parser.add_argument("--syslog", action="store_true", help="listen for the home router's log messages (UDP syslog)")
    parser.add_argument("--router-ip", action="append", default=[], metavar="IP",
                        help="the router's address; only messages from it are accepted (repeat for more)")
    args = parser.parse_args()
    if args.syslog and not args.router_ip:
        parser.error("--syslog needs --router-ip: the address your router sends from (often 192.168.1.1)")
    if args.router_ip and not args.syslog:
        parser.error("--router-ip only applies with --syslog")

    import uvicorn

    cfg = apply_overrides(load_config(), args.set)
    web = WebDetector(cfg, args.run, args.compare)
    print(f"ZeroDrift web app on http://{args.host}:{args.port}")
    app = create_app(web, args.router_ip if args.syslog else None)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        if app.state.router is not None:
            app.state.router.stop()


if __name__ == "__main__":
    main()
