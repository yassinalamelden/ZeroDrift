"""Write the data of the final website (website/) as JSON.

The website is a static Next.js export, so it cannot run the model. This script runs it once and saves what the
pages show:

    python -m scripts.build_site_data            # writes website/public/data/*.json

    site.json      every number on the story page, from results/*.csv (app/web/site_data.py), plus the hero files
    map.json       the UMAP map points (results/embedding_map/)
    explorer.json  the explorer's files: sample lists for each filter, each file's verdict, neighbours and LightGBM
                   score, and the what-if curve (threshold, test TPR / FPR and challenge detection per false-alarm rate)

It needs the checkpoint, the processed .NET data and the LightGBM scores, like `python -m app.web.server`.
`tests/test_site_json.py` checks that site.json still matches the CSVs, so a stale export fails the tests.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from app.web import site_data
from app.web.server import KINDS, WebDetector, sigmoid
from eval.evaluate import threshold_at_fpr
from utils.config import REPO_ROOT, load_config

OUT = REPO_ROOT / "website" / "public" / "data"
SEEDS = 8           # sample lists per filter; "Show other files" steps through them
WHATIF_POINTS = 61  # false-alarm rates from 0.1% to 10%, log spaced, like the explorer's slider


def site_json(web: WebDetector) -> dict:
    site = site_data.build(web.cfg)
    site["hero"] = web.hero()
    site["model"] = {"run": web.run, "file_type": web.det.file_type, "file_type_name": site_data.FILE_TYPES[web.det.file_type],
                     "threshold_logit": web.det.threshold, "threshold": sigmoid(web.det.threshold), "counts": web.info()["counts"]}
    return site


def whatif_curve(web: WebDetector) -> list[dict]:
    test = web.det.splits["test"]
    out = []
    for fpr in np.logspace(np.log10(0.001), np.log10(0.1), WHATIF_POINTS):
        t = threshold_at_fpr(web.val_benign, float(fpr))
        logits = web.det.logits["test"]
        pos, neg = test.y == 1, test.y == 0
        out.append({"fpr": round(float(fpr), 6), "threshold_logit": round(float(t), 5), "threshold": round(sigmoid(t), 5),
                    "test_tpr": round(float((logits[pos] > t).mean()), 5), "test_fpr": round(float((logits[neg] > t).mean()), 5),
                    "challenge_detection": round(float((web.det.logits["challenge"] > t).mean()), 5)})
    return out


def compact(f: dict) -> dict:
    """Drop what the explorer does not show (the threshold is in "info") and round, to keep the file small."""
    for k in ("threshold", "period"):
        f.pop(k, None)
    f["logit"] = round(float(f["logit"]), 4)
    f["probability"] = round(float(f["probability"]), 6)
    f["neighbours"] = [{"similarity": n["similarity"], "label": n["label"], "family": n["family"], "week": n["week"]} for n in f["neighbours"]]
    if "lgbm" in f:
        f["lgbm"] = {"probability": round(float(f["lgbm"]["probability"]), 6), "flagged": f["lgbm"]["flagged"]}
    return f


def explorer_json(web: WebDetector) -> dict:
    lists, keys = {}, []
    for kind in KINDS:
        lists[kind] = []
        for seed in range(SEEDS):
            ids = [f"{s['split']}:{s['row']}" for s in web.samples(kind, seed)]
            lists[kind].append(ids)
            keys += ids
    keys += [f"{h['split']}:{h['row']}" for h in web.hero()]
    files = {}
    for key in dict.fromkeys(keys):
        split, row = key.split(":")
        files[key] = compact(web.file(split, int(row)))
    return {"info": {k: v for k, v in web.info().items() if k in ("run", "file_type", "threshold", "threshold_logit", "counts", "has_lgbm")},
            "kinds": list(KINDS), "lists": lists, "files": files, "whatif": whatif_curve(web)}


def write(name: str, data: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    print(f"{path.relative_to(REPO_ROOT)}  {path.stat().st_size / 1024:.0f} KB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    web = WebDetector(load_config())
    write("site.json", site_json(web), args.out)
    write("map.json", web.map_points(), args.out)
    write("explorer.json", explorer_json(web), args.out)


if __name__ == "__main__":
    main()
