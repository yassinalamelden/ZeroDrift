import numpy as np
import pytest

from train.continual_stream import arrived_blocks, draw_slices, make_blocks, recalibrate
from eval.continual_stats import wilson_interval
from eval.evaluate import threshold_at_fpr


def test_blocks_cover_the_stream_and_never_cross_the_file_boundary():
    b = make_blocks(17, 64, 4)
    assert b[0] == (17, 20) and b[-1] == (61, 64) and len(b) == 12
    with pytest.raises(ValueError):
        make_blocks(49, 56, 8)   # 49-56 contains 52 and 53
    with pytest.raises(ValueError):
        make_blocks(17, 63, 4)

def test_slices_have_exact_sizes_and_never_overlap():
    cal, tr = draw_slices(20_000, 0.025, 0.05, "random", seed=42, block=3)
    assert len(cal) == 500 and len(tr) == 1000 and not set(cal) & set(tr)

def test_calibration_slice_is_the_same_for_every_rule():
    logits = np.random.default_rng(0).normal(size=1000)
    cals = [draw_slices(1000, 0.025, 0.05, r, 42, 5, logits, 0.0)[0] for r in ("none", "random", "uncertainty", "all")]
    assert all(np.array_equal(cals[0], c) for c in cals)

def test_same_seed_same_rows_other_seed_other_rows():
    a = draw_slices(1000, 0.025, 0.05, "random", 42, 1)
    assert all(np.array_equal(x, y) for x, y in zip(a, draw_slices(1000, 0.025, 0.05, "random", 42, 1)))
    assert not np.array_equal(a[1], draw_slices(1000, 0.025, 0.05, "random", 43, 1)[1])

def test_uncertainty_picks_closest_to_threshold_outside_calibration():
    logits = np.arange(100, dtype=float)          # distance to threshold 50 is |i - 50|
    cal, tr = draw_slices(100, 0.1, 0.1, "uncertainty", 42, 0, logits, 50.0)
    rest = np.setdiff1d(np.arange(100), cal)
    expected = rest[np.argsort(np.abs(logits[rest] - 50.0), kind="stable")][:10]
    assert np.array_equal(tr, np.sort(expected))

def test_uncertainty_ties_are_deterministic():
    logits = np.full(200, 3.0)
    a = draw_slices(200, 0.1, 0.1, "uncertainty", 7, 2, logits, 3.0)
    b = draw_slices(200, 0.1, 0.1, "uncertainty", 7, 2, logits, 3.0)
    assert np.array_equal(a[1], b[1]) and not set(a[0]) & set(a[1])

def test_all_takes_every_row_outside_calibration():
    cal, tr = draw_slices(400, 0.025, 0.0, "all", 42, 0)
    assert len(cal) + len(tr) == 400

def test_arrived_blocks_respects_delay():
    assert arrived_blocks(3, 0) == [0, 1, 2, 3]
    assert arrived_blocks(3, 1) == [0, 1, 2]
    assert arrived_blocks(0, 1) == []

def test_recalibrate_keeps_threshold_below_min_benign():
    assert recalibrate(np.arange(50.0), current=9.9, fpr=0.01, min_benign=100) == 9.9
    assert recalibrate(np.arange(1000.0), current=9.9, fpr=0.01, min_benign=100) == threshold_at_fpr(np.arange(1000.0), 0.01)

def test_wilson_interval_matches_known_values():
    lo, hi = wilson_interval(5, 500)
    assert lo == pytest.approx(0.00427, abs=1e-4) and hi == pytest.approx(0.02320, abs=1e-4)
    assert wilson_interval(0, 0) == (0.0, 1.0)

