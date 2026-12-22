"""The final website's data (website/public/data/) must match the results it was built from.

site.json is committed, because building it needs the model and data files. If a results CSV changes and nobody
reruns `python -m scripts.build_site_data`, this test fails.
"""
import json

import pytest

from utils.config import REPO_ROOT

DATA = REPO_ROOT / "website" / "public" / "data"
pytestmark = pytest.mark.skipif(not (DATA / "site.json").exists() or not (REPO_ROOT / "results" / "zerodrift.csv").exists(),
                                reason="needs website/public/data and the committed results/")


def test_site_json_matches_the_results_csvs():
    from app.web import site_data

    saved = json.loads((DATA / "site.json").read_text())
    fresh = json.loads(json.dumps(site_data.build()))   # the same rounding as the saved file
    for key, value in fresh.items():
        assert saved[key] == value, f"site.json is out of date in '{key}': run python -m scripts.build_site_data"
    assert len(saved["hero"]) == 3 and saved["model"]["file_type"] == "Dot_Net"


def test_explorer_json_is_consistent():
    ex = json.loads((DATA / "explorer.json").read_text())
    thr = ex["info"]["threshold_logit"]
    for key, f in ex["files"].items():
        split, row = key.split(":")
        assert (f["split"], f["row"]) == (split, int(row))
        assert f["flagged"] == (f["logit"] > thr)
        assert f["outcome"] == ({1: "caught", 0: "false alarm"} if f["flagged"] else {1: "missed", 0: "correct"})[f["truth"]]
        assert len(f["neighbours"]) == 8
    for kind, seeds in ex["lists"].items():
        assert seeds and all(k in ex["files"] for ids in seeds for k in ids), kind
    # the what-if curve is monotone: more false alarms allowed, more malware caught
    curve = ex["whatif"]
    assert [w["fpr"] for w in curve] == sorted(w["fpr"] for w in curve)
    assert all(a["challenge_detection"] <= b["challenge_detection"] for a, b in zip(curve, curve[1:]))
    one = min(curve, key=lambda w: abs(w["fpr"] - 0.01))
    assert one["threshold_logit"] == pytest.approx(thr, abs=1e-3)
