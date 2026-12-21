import sys

import numpy as np
import polars as pl
import pytest

import eval.error_analysis as ea
from data.dataset import load_split
from eval.embeddings import load_embeddings
from eval.evaluate import threshold_at_fpr


def test_tags_keep_only_this_file_type_and_are_cached(tiny):
    tags = ea.challenge_tags(tiny)
    assert len(tags) == len(load_split(tiny, "challenge").y) and "other" not in tags["sha256"]
    assert set(tags["av_engines"]) == {70} and tags["signed"].sum() == len(tags) // 2
    cached = ea.challenge_tags(tiny)
    assert cached.equals(tags)


def test_antivirus_groups():
    assert ea.av_group(5, 70) == "under 10% of engines"
    assert ea.av_group(7, 70) == "10%-20% of engines"
    assert ea.av_group(14, 70) == "20% or more of engines"


def test_analysis_agrees_with_the_threshold_and_adds_up(tiny):
    summary, tables = ea.analyse(tiny, "zerodrift", ["lgbm", "not_trained"])
    emb, _, _ = load_embeddings(tiny, "zerodrift")
    val = load_split(tiny, "val")
    t = threshold_at_fpr(emb["val"]["logit"][val.y == 0], 0.01)
    caught = emb["challenge"]["logit"] > t
    n = len(caught)

    assert summary["challenge_files"] == n
    assert summary["detected_zerodrift"] == pytest.approx(caught.mean())
    assert len(tables["missed"]) == (~caught).sum()
    parts = ("caught_by_both_lgbm", "only_zerodrift_vs_lgbm", "only_lgbm", "missed_by_both_lgbm")
    assert sum(summary[p] for p in parts) == pytest.approx(1)
    assert "detected_not_trained" not in summary  # no saved scores: skipped

    groups = tables["groups"]
    for grouping in ("family_known", "av_group", "signature", "period"):
        assert groups.filter(pl.col("grouping") == grouping)["files"].sum() == n
    assert tables["families"]["files"].sum() == n

    curve = tables["threshold_curve"].filter(pl.col("model") == "zerodrift")
    assert np.all(np.diff(curve["challenge_detection"].to_numpy()) >= 0)  # more false alarms allowed, more caught
    at_1 = curve.filter(pl.col("val_fpr") == 0.01)["challenge_detection"][0]
    assert at_1 == pytest.approx(summary["detected_zerodrift"])
    assert tables["missed"]["malware_neighbours"].is_between(0, 1).all()


def test_scores_of_other_data_are_refused(tiny):
    metas = {s: load_split(tiny, s).meta for s in ("val", "test", "challenge")}
    assert ea.saved_scores(tiny, "nothing", metas) is None
    metas["test"] = metas["test"].reverse()
    with pytest.raises(ValueError, match="do not match"):
        ea.saved_scores(tiny, "lgbm", metas)


def test_main_writes_every_table(tiny, monkeypatch, tmp_path):
    monkeypatch.setattr(ea, "load_config", lambda: tiny)
    monkeypatch.setattr(sys, "argv", ["error_analysis"])
    ea.main()
    out = tmp_path / "results" / "error_analysis" / "Dot_Net"
    assert {p.name for p in out.iterdir()} == {"groups.csv", "families.csv", "threshold_curve.csv", "missed.csv"}
    row = pl.read_csv(tmp_path / "results" / "error_analysis.csv").row(0, named=True)
    assert row["compare"] == "lgbm" and row["challenge_files"] == 128
