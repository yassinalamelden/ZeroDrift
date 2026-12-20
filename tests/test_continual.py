"""Study controls and timing checks on a real ZeroDrift learner."""
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from data.dataset import load_split
from eval.evaluate import threshold_at_fpr
from train import continual, train_zerodrift
from train.continual import (RUNS, Stream, ZeroDriftLearner, load_start_model, load_stream, predict_array,
                             run_stream, start_config, week_rows)
from train.continual_stream import draw_slices
from utils import results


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


def test_lgbm_random_uses_the_same_training_rows_as_random(stream_cfg, study):
    start = start_config(stream_cfg)
    val = load_split(start, "val")
    learner = continual.LgbmLearner(stream_cfg, load_split(start, "train"), val)
    threshold = threshold_at_fpr(learner.score(val.X[val.y == 0]), 0.01)
    tree_trace, neural_trace = [], []
    run_stream(stream_cfg, RUNS["lgbm_random"], 0.2, 42, study[1], learner, threshold, tree_trace)
    study[0]("random", neural_trace)
    pools = [e["pool"] for e in tree_trace if e["event"] == "update"]
    assert len(pools) == 12
    assert pools == [e["pool"] for e in neural_trace if e["event"] == "update"]


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_reference(cfg, weekly):
    folder = Path(cfg["paths"]["results"]) / "weekly" / cfg["data"]["file_type"]
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "horizon_old_zerodrift.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, ["week", "tpr_at_1fpr", "fpr"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(weekly)


def test_main_writes_block_and_weekly_rows(stream_cfg, study, monkeypatch, tmp_path):
    write_reference(stream_cfg, study[0]("frozen")[1])
    monkeypatch.setattr(continual, "load_config", lambda: stream_cfg)
    monkeypatch.setattr(continual.torch.cuda, "is_available", lambda: False)
    stream_cfg["continual"]["seeds"] = [7, 8]
    monkeypatch.setattr("sys.argv", ["continual", "--runs", "frozen", "random", "--seeds", "42"])
    writes = []
    replace = results.os.replace

    def record_replace(src, dst):
        if Path(dst).parent == tmp_path / "results":
            writes.append(Path(dst).name)
        replace(src, dst)

    monkeypatch.setattr(results.os, "replace", record_replace)
    continual.main()
    assert writes == ["continual_weekly.csv", "continual.csv"] * 2
    started = set()
    for filename, count in [("continual.csv", 12), ("continual_weekly.csv", 48)]:
        rows = read_rows(tmp_path / "results" / filename)
        assert len(rows) == 2 * count
        assert [r["run"] for r in rows].count("frozen") == count
        assert [r["run"] for r in rows].count("random") == count
        assert {r["seed"] for r in rows} == {"42"}
        assert {"run", "share", "delay", "seed", "block", "started", "tpr_at_1fpr", "fpr",
                "fpr_low", "fpr_high", "labels_used"} <= rows[0].keys()
        started.update(r["started"] for r in rows)
    assert len(started) == 1


def test_run_stream_prints_a_line_per_block_before_its_update(study, capsys):
    blocks, _ = study[0]("random")
    lines = capsys.readouterr().out.splitlines()
    block_lines = [line for line in lines if line.startswith("  block ")]
    assert len(block_lines) == 12 == len(blocks)
    assert block_lines[0].startswith("  block 17-20  TPR@1%FPR ")
    assert block_lines[-1].endswith(f"labels {blocks[-1]['labels_used']:,}")
    assert all("FPR " in line and "thr " in line for line in block_lines)
    assert len([line for line in lines if line.startswith("    update ")]) == 12
    first = lines.index(block_lines[0])
    assert lines[first + 1].startswith("    update ") and lines[first + 2] == block_lines[1]


def test_main_prints_plan_headers_and_eta(stream_cfg, monkeypatch, capsys):
    monkeypatch.setattr(continual, "load_config", lambda: stream_cfg)
    monkeypatch.setattr(continual.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("sys.argv", ["continual", "--runs", "random", "--shares", "0.2",
                                     "--seeds", "42", "43"])
    continual.main()
    out = capsys.readouterr().out
    assert "Device: cpu | 2 combinations (run share seed): random 0.2 42, random 0.2 43" in out
    assert "[1/2] random  share 20.0%  seed 42" in out and "[2/2] random  share 20.0%  seed 43" in out
    assert out.count("| ETA ") == 2 and out.rstrip().endswith("Next: python -m eval.continual_stats")


def test_main_filters_by_shares(stream_cfg, monkeypatch):
    stream_cfg["continual"]["train_shares"] = [0.1, 0.2]
    monkeypatch.setattr(continual, "load_config", lambda: stream_cfg)
    monkeypatch.setattr("sys.argv", ["continual", "--runs", "random", "--shares", "0.2"])
    continual.main()
    rows = read_rows(Path(stream_cfg["paths"]["results"]) / "continual.csv")
    assert len(rows) == 12 and {float(r["share"]) for r in rows} == {0.2}


def test_check_frozen_counts_files(stream_cfg, study):
    weekly = study[0]("frozen")[1]
    write_reference(stream_cfg, weekly)
    assert continual.check_frozen(stream_cfg, weekly) == 0
    weekly[3]["fpr"] += 2 / 50
    assert continual.check_frozen(stream_cfg, weekly) == 2


def test_log_rows_matches_single_writes_with_new_columns(tmp_path):
    batch, single = tmp_path / "batch.csv", tmp_path / "single.csv"
    for path in (batch, single):
        results.log_metrics(path, "old", {"auc": 0.9})
    rows = [{"run": "first", "auc": 0.8}, {"run": "second", "f1": 0.7, "seed": 44}]
    results.log_rows(batch, rows, seed=42)
    for row in rows:
        results.log_metrics(single, row["run"], row, seed=42)
    batched, singles = read_rows(batch), read_rows(single)
    for row in batched + singles:
        assert row.pop("timestamp")
    assert batched == singles
    assert [row["f1"] for row in batched] == ["", "", "0.7"]
    assert [row["seed"] for row in batched] == ["", "42", "44"]
