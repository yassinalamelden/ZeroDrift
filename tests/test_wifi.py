"""Issue #15 part 1: Wi-Fi data splits, features and models, on small synthetic captures."""
import numpy as np
import polars as pl
import pytest
import torch

from data.wifi import Featurizer, as_number, build, load_frames
from models.wifi_mlp import WifiMLP, attack_score
from utils.config import load_config

ATTACKS = {"deauth": ("0x000c", 26), "beacon_flood": ("0x0008", 300), "evil_twin": ("0x0005", 180)}


def capture(rng, attack: str, n: int = 900) -> pl.DataFrame:
    """Normal frames all the way through; the attack in one burst in the middle third (as in a lab capture)."""
    sub, size = ATTACKS[attack]
    is_attack = np.zeros(n, bool)
    is_attack[n // 3: 2 * n // 3] = rng.random(n // 3) < 0.6
    return pl.DataFrame({
        "frame.number": [str(i + 1) for i in range(n)],
        "frame.time_epoch": [f"{1700000000 + i * 0.01:.3f}" for i in range(n)],
        "wlan.sa": [f"02:00:00:00:00:{(9 if a else rng.integers(1, 5)):02x}" for a in is_attack],
        "wlan.ssid": ["LabNet"] * n,
        "wlan.fc.type_subtype": [sub if a else rng.choice(["0x0028", "0x0008", "0x0004"]) for a in is_attack],
        "frame.len": [str(int(size + rng.normal(0, 3)) if a else int(rng.integers(60, 1500))) for a in is_attack],
        "wlan.fc.retry": [str(bool(rng.random() < (0.5 if a else 0.1))) for a in is_attack],
        "radiotap.dbm_antsignal": [str(int(rng.normal(-40 if a else -60, 4))) for a in is_attack],
        "_ws.col.protocol": [("802.11" if a else rng.choice(["TCP", "UDP", "802.11"])) for a in is_attack],
        "Label": [attack if a else "Normal" for a in is_attack],
    })


@pytest.fixture
def wifi(tmp_path):
    cfg = load_config()
    rng = np.random.default_rng(0)
    raw = tmp_path / "wpa3"
    raw.mkdir()
    for attack in ATTACKS:
        capture(rng, attack).write_csv(raw / f"{attack}.csv")
    cfg["wifi"]["data"].update(raw_dir=str(raw), min_class_rows=20)
    cfg["wifi"]["lgbm"]["rounds"] = 30
    cfg["wifi"]["lgbm"]["params"].update(min_data_in_leaf=20, learning_rate=0.1)  # sized for these few thousand frames
    cfg["wifi"]["mlp"].update(block_dims=[32, 16], epochs=3, batch_size=256)
    return cfg


def test_splits_follow_time_inside_each_capture_and_class(wifi):
    frames = load_frames(wifi)
    order = (frames.group_by("_capture", "_label", "_split").agg(pl.col("_row").min().alias("lo"), pl.col("_row").max().alias("hi")))
    for (cap, label), g in order.group_by("_capture", "_label"):
        span = {r["_split"]: (r["lo"], r["hi"]) for r in g.to_dicts()}
        assert set(span) == {"train", "val", "test"}, (cap, label)  # every class in every part
        assert span["train"][1] < span["val"][0] and span["val"][1] < span["test"][0], (cap, label)
    shares = frames.group_by("_split").agg(pl.len()).to_dict(as_series=False)
    share = dict(zip(shares["_split"], np.array(shares["len"]) / frames.height))
    assert share["train"] == pytest.approx(0.70, abs=0.03) and share["test"] == pytest.approx(0.15, abs=0.03)


def test_identifiers_are_dropped_and_features_fit_on_training_rows_only(wifi):
    data = build(wifi)
    assert data.classes[0] == "Normal" and set(data.classes[1:]) == set(ATTACKS)
    for name in ("wlan.sa", "wlan.ssid", "frame.number", "frame.time_epoch"):
        assert not any(f == name or f.startswith(name + "=") for f in data.features), name
    assert "frame.len" in data.features and "wlan.fc.type_subtype" in data.features
    assert any(f.startswith("_ws.col.protocol=") for f in data.features)
    # a value that only appears outside the training rows gets no column of its own
    train = pl.DataFrame({"kind": ["a", "b", "a", None], "n": ["1", "2", "3", "4"]})
    f = Featurizer.fit(train, max_categories=8)
    assert f.categories == {"kind": ["a", "b"]} and f.numeric == ["n"]
    X = f.transform(pl.DataFrame({"kind": ["zzz"], "n": ["2"]}))
    other = f.names().index("kind=<other>")
    assert X.shape == (1, len(f.names())) and X[0, other] > 0
    assert as_number(pl.Series(["0x000c", "12", "True", "x", "3,4"])).to_list() == [12.0, 12.0, 1.0, None, 3.0]


def test_an_unseen_attack_is_never_in_training_or_validation(wifi):
    data = build(wifi, exclude="deauth")
    k = data.classes.index("deauth")
    assert (data.y["train"] != k).all() and (data.y["val"] != k).all() and (data.y["test"] == k).any()


def test_both_models_learn_and_repeat_with_the_same_seed(wifi):
    from train.train_wifi import evaluate, fit_lgbm, fit_mlp, unseen

    data = build(wifi)
    _, prob = fit_lgbm(wifi, data)
    metrics, per_class, threshold = evaluate(wifi, data, prob)
    assert metrics["test_roc_auc"] > 0.9 and metrics["test_macro_f1"] > 0.6
    assert [r["class"] for r in per_class] == data.classes and 0 <= threshold <= 1
    runs = []
    for _ in range(2):
        _, prob = fit_mlp(wifi, data, "cpu")
        runs.append(evaluate(wifi, data, prob)[0])
    assert runs[0] == runs[1]
    row = unseen(wifi, load_frames(wifi), "deauth", "lgbm", "cpu")
    assert row["held_out"] == "deauth" and row["test_frames"] > 0 and 0 <= row["detection_rate"] <= 1


def test_model_output_shapes():
    m = WifiMLP(10, 4, [16, 8], 0.1).eval()
    logits = m(torch.randn(5, 10))
    assert logits.shape == (5, 4)
    s = attack_score(logits)
    assert s.shape == (5,) and ((s >= 0) & (s <= 1)).all()
