"""Study controls and timing checks on a real ZeroDrift learner."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from data.dataset import load_split
from eval.evaluate import threshold_at_fpr
from train import train_zerodrift
from train.continual import (RUNS, Stream, ZeroDriftLearner, load_start_model, load_stream, predict_array,
                             run_stream, start_config, week_rows)
from train.continual_stream import draw_slices


@pytest.fixture
def study(stream_cfg):
    """Run each arm from an independent copy of the same validation checkpoint."""
    model, scaler, threshold = load_start_model(stream_cfg, "cpu")
    stream = load_stream(stream_cfg)
    replay = load_split(start_config(stream_cfg), "train")

    def run(name, trace=None):
        learner = ZeroDriftLearner(stream_cfg, deepcopy(model), scaler, "cpu", replay)
        share = 0.0 if RUNS[name].rule == "none" else 0.2
        return run_stream(stream_cfg, RUNS[name], share, 42, stream, learner, threshold, trace)

    return run, stream, model, scaler, threshold


def test_start_model_is_trained_and_saved_when_missing(stream_cfg, monkeypatch):
    path = Path(stream_cfg["paths"]["checkpoints"]) / "Dot_Net" / "old_window.pt"
    assert not path.exists()
    model, scaler, threshold = load_start_model(stream_cfg, "cpu")
    assert path.is_file() and scaler.weeks == (1, 12) and not model.training
    monkeypatch.setattr(train_zerodrift, "fit", lambda *args: pytest.fail("retrained a saved model"))
    assert load_start_model(stream_cfg, "cpu")[2] == threshold


def test_frozen_matches_scoring_the_start_model_directly(study):
    run, stream, model, scaler, threshold = study
    blocks, weekly = run("frozen")
    expected = []
    for split in stream.splits:
        assert isinstance(split.X, np.memmap)
        scores = predict_array(model, scaler.transform(split.X), "cpu")
        expected.extend(week_rows(split.y, split.meta["week"].to_numpy(), scores, threshold))
    assert [row["week"] for row in weekly] == list(range(17, 65))
    for row, direct in zip(weekly, expected, strict=True):
        assert {key: row[key] for key in direct} == direct
    assert all(row["labels_used"] == 0 for row in blocks + weekly)


def test_no_label_is_used_before_its_block_is_scored(study):
    trace = []
    blocks, _ = study[0]("random_delay1", trace)
    scored = set()
    updates = [e for e in trace if e["event"] == "update"]
    assert [e["block"] for e in updates] == list(range(1, 12))
    reserved = set.union(*(e["calibration_slice"] for e in updates))
    for event in trace:
        k = event["block"]
        if event["event"] == "score":
            scored.add(k)
        else:
            assert k in scored and len(event["pool"]) == 80 * k
            assert len(event["calibration_slice"]) == 80 * k
            assert event["calibration"] == {
                (b, i) for b, i in event["calibration_slice"]
                if b >= k - 2 and study[1].splits[b].y[i] == 0
            }
            assert all(b in scored and b < k for b, _ in event["pool"] | event["calibration_slice"])
            assert not reserved & event["pool"]
    assert [r["labels_used"] for r in blocks] == [160 * k for k in range(1, 13)]


def mean_tpr(rows, first, last):
    return np.mean([r["tpr_at_1fpr"] for r in rows if first <= r["week"] <= last])


def test_random_beats_frozen_after_the_switch_and_not_before(study):
    run = study[0]
    frozen, random = run("frozen")[1], run("random")[1]
    assert mean_tpr(random, 33, 64) > mean_tpr(frozen, 33, 64) + 0.1
    assert abs(mean_tpr(random, 17, 28) - mean_tpr(frozen, 17, 28)) < 0.05


def test_shuffled_labels_do_worse_than_random(study):
    run = study[0]
    assert mean_tpr(run("shuffled_labels")[1], 33, 64) < mean_tpr(run("random")[1], 33, 64)


def test_threshold_stays_with_too_few_calibration_files(stream_cfg, study):
    stream_cfg["continual"]["min_benign"] = 10**6
    blocks, weekly = study[0]("threshold_only")
    assert all(r["threshold"] == study[4] for r in blocks + weekly)
    assert [r["labels_used"] for r in blocks] == [80 * k for k in range(1, 13)]


def test_same_seed_gives_identical_rows(study):
    assert study[0]("uncertainty") == study[0]("uncertainty")


@pytest.mark.parametrize("name", ["threshold_only", "random"])
def test_threshold_uses_recent_benign_rows_after_update(name, stream_cfg, study):
    """Rebuild the expected thresholds independently of the loop and its trace."""
    _, stream, model, scaler, validation = study
    stream = Stream(stream.blocks[:4], stream.splits[:4])
    spec = RUNS[name]
    share = 0.2 if spec.updates else 0.0
    replay = load_split(start_config(stream_cfg), "train")
    learner = ZeroDriftLearner(stream_cfg, deepcopy(model), scaler, "cpu", replay)
    blocks, _ = run_stream(stream_cfg, spec, share, 42, stream, learner, validation)
    assert blocks[0]["threshold"] == validation
    assert blocks[1]["threshold"] != validation

    reference = ZeroDriftLearner(stream_cfg, deepcopy(model), scaler, "cpu", replay)
    benign, features, labels = [], [], []
    for k, split in enumerate(stream.splits[:3]):
        cal, train = draw_slices(len(split.y), 0.2, share, spec.rule, 42, k)
        benign.append(split.X[cal[split.y[cal] == 0]])
        if spec.updates:
            features.append(split.X[train])
            labels.append(split.y[train])
            reference.update(np.concatenate(features), np.concatenate(labels), 42, k)
        scores = reference.score(np.concatenate(benign[-2:]))
        assert blocks[k + 1]["threshold"] == threshold_at_fpr(scores, 0.01)
