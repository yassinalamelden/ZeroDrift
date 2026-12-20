import sys

import polars as pl

import data.report as dr


def test_weekly_counts_and_families_add_up(tiny):
    meta = dr.read_meta(tiny)
    weekly, families = dr.weekly(meta), dr.families(meta)
    assert weekly["week"].to_list() == list(range(1, 65))
    assert (weekly["benign"] + weekly["malicious"]).sum() == len(meta.filter(pl.col("file") != "challenge"))
    assert set(weekly["split"]) == {"train", "val", "test"}
    assert weekly["family_share"].is_between(0, 1).all()
    malware = meta.filter(pl.col("label") == 1)
    assert families.select(pl.sum_horizontal("train", "val", "test", "challenge")).to_series().sum() == len(malware)
    assert "(no family label)" in families["family"]


def test_main_writes_both_tables(tiny, monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "load_config", lambda: tiny)
    monkeypatch.setattr(sys, "argv", ["report"])
    dr.main()
    out = tmp_path / "results" / "data_report" / "Dot_Net"
    assert (out / "weekly.csv").exists() and (out / "families.csv").exists()
