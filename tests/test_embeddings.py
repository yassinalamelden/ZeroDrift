import os
import sys

import numpy as np
import polars as pl
import torch

import eval.embeddings as em
from data.dataset import load_split
from models.checkpoint import checkpoint_path, load_checkpoint


def test_cache_holds_the_checkpoint_outputs_and_is_rebuilt_for_a_newer_checkpoint(tiny):
    emb, scaler, ckpt = em.load_embeddings(tiny, "zerodrift")
    model, _, _ = load_checkpoint(checkpoint_path(tiny, "zerodrift"))
    test = load_split(tiny, "test")
    with torch.no_grad():
        logit, z = model(torch.from_numpy(scaler.transform(test.X[:])))
    assert np.allclose(emb["test"]["logit"], logit.numpy(), atol=1e-5)
    assert np.allclose(emb["test"]["z"], z.numpy(), atol=1e-5)
    assert {s: len(v["logit"]) for s, v in emb.items()} == {s: len(load_split(tiny, s).y) for s in em.ALL_SPLITS}

    cache = em.cache_path(tiny, "zerodrift")
    first = cache.stat().st_mtime_ns
    em.load_embeddings(tiny, "zerodrift")
    assert cache.stat().st_mtime_ns == first  # read, not rebuilt
    ckpt_file = checkpoint_path(tiny, "zerodrift")
    os.utime(ckpt_file, (cache.stat().st_mtime + 10,) * 2)
    em.load_embeddings(tiny, "zerodrift")
    assert cache.stat().st_mtime_ns != first


def test_nearest_uses_cosine_similarity_best_first():
    ref = np.array([[1, 0], [0, 1], [10, 1], [-1, 0]], dtype=np.float32)
    idx, sim = em.nearest(ref, np.array([[2, 0.1]], dtype=np.float32), k=3)
    assert idx[0, 0] == 2 and idx[0, 1] == 0 and idx[0, 2] == 1
    assert sim[0, 0] > sim[0, 1] > sim[0, 2] and sim[0, 0] <= 1 + 1e-6


def test_majority_vote_breaks_ties_by_the_closer_neighbour():
    assert em._majority(np.array(["b", "a", "a", "b", "c"], dtype=object)) == "b"
    assert em._majority(np.array(["c", "a", "a"], dtype=object)) == "a"


def test_family_test_finds_families_in_both_spaces(tiny):
    emb, scaler, ckpt = em.load_embeddings(tiny, "zerodrift")
    scores = em.family_test(emb, scaler, em.run_config(tiny, ckpt), seed=0)
    assert scores["families"] == 3
    assert scores["input_top1"] > 0.9  # each family has its own direction in the features
    assert scores["embedding_top1"] > scores["most_common_family_share"]


def test_map_places_every_challenge_file_and_keeps_the_threshold(tiny, monkeypatch):
    for name, value in (("MAP_PER_FAMILY", 60), ("MAP_BENIGN", 120), ("MAP_OTHER", 40), ("MAP_TEST", 80)):
        monkeypatch.setattr(em, name, value)
    emb, _, ckpt = em.load_embeddings(tiny, "zerodrift")
    table = em.build_map(emb, em.run_config(tiny, ckpt), ckpt["threshold"], seed=0)
    counts = dict(table.group_by("split").len().iter_rows())
    assert counts == {"train": 3 * 60 + 40 + 120, "test": 80, "challenge": 128}
    assert table.filter(pl.col("split") == "train")["group"].n_unique() == 5  # 3 families, other malware, benign
    challenge = table.filter(pl.col("split") == "challenge")
    assert (challenge["flagged"].to_numpy() == (emb["challenge"]["logit"] > ckpt["threshold"])).all()
    assert table.select(pl.col("x", "y").is_finite().all()).row(0) == (True, True)


def test_main_writes_the_family_scores(tiny, monkeypatch):
    monkeypatch.setattr(em, "load_config", lambda: tiny)
    monkeypatch.setattr(sys, "argv", ["embeddings", "--no-map"])
    em.main()
    row = pl.read_csv(f"{tiny['paths']['results']}/embeddings.csv").row(0, named=True)
    assert row["run"] == "zerodrift" and row["file_type"] == "Dot_Net"
    assert 0 <= row["embedding_top1"] <= 1 and row["query_files"] > 0


def test_cache_is_used_whatever_its_date_when_the_arrays_are_missing(tiny):
    """The hosted demo has the cache and the checkpoint but not the arrays, and file dates are not kept."""
    emb, _, _ = em.load_embeddings(tiny, "zerodrift")
    cache, ckpt_file = em.cache_path(tiny, "zerodrift"), checkpoint_path(tiny, "zerodrift")
    os.utime(ckpt_file, (cache.stat().st_mtime + 10,) * 2)  # checkpoint looks newer than the cache
    from data.dataset import processed_dir

    for name in ("train", "test", "challenge"):
        (processed_dir(tiny) / f"X_{name}.npy").unlink()
    again, _, _ = em.load_embeddings(tiny, "zerodrift")
    assert np.array_equal(again["test"]["logit"], emb["test"]["logit"])
    cache.unlink()
    import pytest

    with pytest.raises(FileNotFoundError):
        em.load_embeddings(tiny, "zerodrift")
