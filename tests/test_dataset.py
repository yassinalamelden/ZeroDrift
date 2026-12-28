import numpy as np
import polars as pl
import pytest
import torch

from data.dataset import load_split, make_loader, processed_dir
from data.preprocess import Scaler, fit_scaler, get_scaler

ROWS_PER_WEEK = 10


@pytest.fixture
def cfg(tmp_path):
    """Small copy of the real layout. Weeks 49+ have a shifted distribution, so leakage is visible."""
    folder = tmp_path / "Dot_Net"
    folder.mkdir()
    rng = np.random.default_rng(0)

    def write(name, weeks):
        week = np.repeat(weeks, ROWS_PER_WEEK)
        X = rng.normal(size=(len(week), 4)).astype(np.float32)
        X[week >= 49] += 1000
        X[:, 3] = 7  # constant feature
        np.save(folder / f"X_{name}.npy", X)
        pl.DataFrame({"week": week.astype(np.int16), "label": (np.arange(len(week)) % 2).astype(np.int8)}).write_parquet(
            folder / f"meta_{name}.parquet"
        )

    write("train", np.arange(1, 53))
    write("test", np.arange(53, 65))
    write("challenge", np.arange(1, 65))
    return {
        "seed": 42,
        "paths": {"processed": str(tmp_path)},
        "data": {"file_type": "Dot_Net", "train_weeks": [1, 48], "val_weeks": [49, 52], "test_weeks": [53, 64],
                 "log_transform": True, "standardize": True, "clip": 10.0, "num_workers": 0},
        "train": {"batch_size": 32},
    }


def test_splits_cover_the_right_weeks(cfg):
    seen = {s: set(load_split(cfg, s).meta["week"]) for s in ("train", "val", "test", "challenge")}
    assert seen["train"] == set(range(1, 49))
    assert seen["val"] == set(range(49, 53))
    assert seen["test"] == set(range(53, 65))
    assert seen["challenge"] == set(range(1, 65))


def test_split_stays_on_disk(cfg):
    assert isinstance(load_split(cfg, "val").X, np.memmap)


def test_scaler_never_sees_validation_weeks(cfg):
    before = get_scaler(cfg)
    folder = processed_dir(cfg)
    path = folder / "X_train.npy"
    X = np.load(path)
    X[48 * ROWS_PER_WEEK :] = -5e6
    np.save(path, X)
    (folder / "scaler.npz").unlink()
    after = get_scaler(cfg)
    assert np.array_equal(before.mean, after.mean) and np.array_equal(before.std, after.std)


def test_scaled_training_data_is_standardized(cfg):
    scaler = get_scaler(cfg)
    Z = scaler.transform(load_split(cfg, "train").X)
    assert np.allclose(Z[:, :3].mean(0), 0, atol=1e-5) and np.allclose(Z[:, :3].std(0), 1, atol=1e-4)
    assert (Z[:, 3] == 0).all()


def test_chunked_fit_matches_numpy(monkeypatch):
    X = np.random.default_rng(1).lognormal(3, 2, size=(1003, 5)).astype(np.float32)
    monkeypatch.setattr("data.preprocess.CHUNK", 100)
    s = fit_scaler(X, (1, 48), True, True, 10.0)
    assert np.allclose(s.mean, np.log1p(X).mean(0), rtol=1e-5) and np.allclose(s.std, np.log1p(X).std(0), rtol=1e-5)


def test_extreme_values_are_clipped():
    s = Scaler(np.zeros(1, np.float32), np.full(1, 1e-3, np.float32), True, 10.0, (1, 48))
    assert s.transform(np.array([[4e9], [-4e9]], np.float32)).tolist() == [[10.0], [-10.0]]


def test_scaler_is_refitted_when_training_weeks_change(cfg):
    get_scaler(cfg)
    cfg["data"]["train_weeks"] = [1, 12]
    assert get_scaler(cfg).weeks == (1, 12)


def test_same_seed_gives_same_batches_and_epochs_differ(cfg):
    def epoch(loader):
        return torch.cat([rows for _, _, rows in loader]).tolist()

    a, b = make_loader(cfg, "train"), make_loader(cfg, "train")
    first = epoch(a)
    assert first == epoch(b)
    assert first != epoch(a)
    cfg["seed"] = 7
    assert first != epoch(make_loader(cfg, "train"))


def test_batches_line_up_with_labels_and_metadata(cfg):
    split, scaler = load_split(cfg, "train"), get_scaler(cfg)
    for x, y, rows in make_loader(cfg, "train"):
        assert x.shape == (32, 4) and x.dtype == y.dtype == torch.float32
        assert np.array_equal(y.numpy(), split.meta["label"].to_numpy()[rows])
        assert np.allclose(x.numpy(), scaler.transform(split.X[rows.numpy()]))


def test_evaluation_keeps_every_row_in_order(cfg):
    rows = torch.cat([r for _, _, r in make_loader(cfg, "test")])
    assert rows.tolist() == list(range(12 * ROWS_PER_WEEK))


def test_split_loads_labels_and_metadata_without_the_feature_array(cfg):
    """The hosted demo ships the metadata but not the arrays."""
    with_x = load_split(cfg, "test")
    y, meta = with_x.y.copy(), with_x.meta
    del with_x  # Windows cannot delete a memory-mapped file
    (processed_dir(cfg) / "X_test.npy").unlink()
    without_x = load_split(cfg, "test")
    assert without_x.X is None
    assert (without_x.y == y).all() and without_x.meta.equals(meta)
