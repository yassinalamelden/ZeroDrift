import numpy as np
import polars as pl
import pytest

from eval.drift_cause import (
    column_psi, domain_classifier, fp_profile, fraction_removed, group_shift,
    neutralize, shap_by_group, stage_a, stage_b, verdict,
)
from eval import drift_cause

GROUPS = {"a": slice(0, 10), "b": slice(10, 20), "c": slice(20, 30)}


@pytest.fixture
def windows():
    old = np.random.default_rng(43).normal(0, 0.02, (600, 30))
    new = old.copy()
    new[:, 10:15] += 3
    return old, new


def test_column_psi_is_zero_for_same_data_and_large_for_a_shift(windows):
    old, new = windows
    old[:, 29] = 1
    assert np.isnan(column_psi(old, new)[29])
    np.testing.assert_array_equal(column_psi(old, old)[:29], 0)
    assert min(column_psi(old, new)[10:15]) > 1


def test_group_shift_ranks_the_shifted_group_first(windows):
    shifts = group_shift(*windows, GROUPS)
    assert max(shifts, key=shifts.get) == "b"


def test_domain_classifier_finds_the_shifted_group(windows):
    auc, gain = domain_classifier(*windows, GROUPS, 42, 10)
    assert auc > 0.9
    assert max(gain, key=gain.get) == "b"
    assert sum(gain.values()) == pytest.approx(1)


def test_neutralize_copies_and_zeroes_only_those_columns():
    x = np.ones((2, 3))
    result = neutralize(x, np.array([0, 2]))
    np.testing.assert_array_equal(result, [[0, 1, 0], [0, 1, 0]])
    np.testing.assert_array_equal(x, 1)


def test_fraction_removed_known_values():
    assert fraction_removed(0.06, 0.015, 0.01) == pytest.approx(0.9)


def test_stage_a_and_b_prove_the_planted_cause(windows):
    old, new = windows
    malware = old.copy()
    malware[:, 0] += 30
    after = np.vstack([new, malware])
    labels = np.repeat([0, 1], len(old))

    def score(x):
        return x[:, 0] + x[:, 10:15].sum(axis=1)

    a = stage_a(score, after, labels, 1, 0, GROUPS)
    assert a.sort("fraction_removed", descending=True)["group"][0] == "b"
    psi = column_psi(old[:, 10:20], new[:, 10:20])
    b = stage_b(score, after, labels, 1, 0, np.arange(10, 20), psi, [5, 20, 50], 20, 42)
    assert set(b["k"]) == {5, 10}
    five = b.filter(pl.col("k") == 5)
    assert five.filter(pl.col("kind") == "top")["fraction_removed"][0] > five.filter(pl.col("kind") == "random")["fraction_removed"].max()
    decision = verdict(b, 0.05)
    assert decision == {"proven": True, "k": 5, "fraction": 1, "control_p95": 0,
                        "wins": 20, "empirical_p": 1 / 21}
    assert "tpr_at_threshold" in a.columns and "tpr_at_threshold" in b.columns
    assert (a["tpr_at_threshold"] <= 1).all()


def test_verdict_rejects_when_tpr_collapses():
    b = pl.DataFrame({"kind": ["top", "random"], "k": [5, 5],
                      "fraction_removed": [1., 0.], "tpr_drop": [.2, 0.]})
    assert verdict(b, 0.05)["proven"] is False


def test_profile_counts_files_and_includes_imported_functions():
    record = {"imports": {"A.dll": ["func", "func"]}}
    df = fp_profile([record, {}], [{}, {}, {}, {}], min_count=1)
    row = df.filter(pl.col("field") == "import_function").row(0, named=True)
    assert (row["count_fp"], row["share_fp"], row["count_ref"], row["lift"]) == (1, .5, 0, 2)


def test_shap_sums_signed_contributions_and_drops_bias():
    class Booster:
        def predict(self, x, pred_contrib):
            assert pred_contrib
            return np.array([[1, 2, -3, 100], [3, -2, 5, 100]])
    assert shap_by_group(Booster(), np.ones((2, 3)), {"a": slice(0, 2), "b": slice(2, 3)}) == {"a": 2, "b": 1}


def test_psi_detects_sparse_values_below_a_common_maximum():
    ref = np.zeros((100, 1))
    ref[0] = -1
    cur = ref.copy()
    cur[:90] = -1
    assert column_psi(ref, cur)[0] > 1


def test_measured_post_clip_mean_replaces_only_selected_columns():
    x = np.array([[1., 3.], [2., 4.]])
    result = neutralize(x, np.array([1]), np.array([.12, -.08]))
    np.testing.assert_array_equal(result, [[1., -.08], [2., -.08]])


@pytest.mark.parametrize("n_fp,cutoff", [(100, 20), (2050, 21)])
def test_low_count_high_lift_cannot_outrank_supported_value(n_fp, cutoff):
    common = {"file_property": ["common"]}
    rare = {"file_property": ["rare"]}
    fp = [rare] * (cutoff - 1) + [common] * cutoff + [{}] * (n_fp - 2 * cutoff + 1)
    profile = fp_profile(fp, [common] * 100)
    assert profile.select("value", "count_fp").rows() == [("common", cutoff)]


def control_table(k, top, controls):
    return pl.DataFrame({"k": [k] * (len(controls) + 1),
                         "kind": ["top"] + ["random"] * len(controls),
                         "fraction_removed": [top, *controls],
                         "tpr_drop": [0.] * (len(controls) + 1)})


def test_verdict_rejects_equality_with_p95():
    assert not verdict(control_table(5, .5, [0.] * 10 + [.5] * 10), .05)["proven"]


def test_verdict_uses_smallest_passing_k_even_if_its_top_loses_to_best_control():
    tables = [control_table(k, top, [0.] * 19 + [1.])
              for k, top in [(50, .8), (20, .6), (5, .02)]]
    assert verdict(pl.concat(tables), .05) == {
        "proven": True, "k": 20, "fraction": .6, "control_p95": pytest.approx(.05),
        "wins": 19, "empirical_p": pytest.approx(2 / 21)}


def test_verdict_rejects_top_between_p90_and_p95():
    # With these 20 controls, linear interpolation gives p90=.1 and p95=1.
    assert not verdict(control_table(5, .6, [0.] * 18 + [1., 1.]), .05)["proven"]


def test_empirical_p_counts_tied_controls_against_the_top():
    assert drift_cause.control_comparison(.5, np.array([.1, .5, .5, .9])) == (1, .8)


def _decision(fraction, wins=20):
    return {"proven": True, "fraction": fraction, "k": 5, "control_p95": .2,
            "wins": wins, "empirical_p": (21 - wins) / 21}


def test_partial_cause_is_reported_as_an_in_sample_lead():
    text = drift_cause.verdict_sentence(_decision(.154), "imports", 20)
    assert text == (
        "In-sample partial cause at k=5: neutralizing 5 imports columns removes 15.4% of the FPR jump; "
        "it beats 20/20 random controls (empirical p = 1/21 ≈ 0.048, the smallest 20 controls allow), "
        "but the group and k were chosen on these same weeks, so treat this as a lead, not a proof. "
        "84.6% of the jump is unexplained.")
    assert drift_cause.verdict_sentence({"proven": False}, "imports", 20) == "No cause proven."


def test_cause_at_half_the_jump_keeps_the_in_sample_caveat():
    text = drift_cause.verdict_sentence(_decision(.5, wins=19), "imports", 20)
    assert text.startswith("Cause proven at k=5")
    assert "beats 19/20 random controls (empirical p = 2/21 ≈ 0.095)" in text
    assert "the smallest" not in text
    assert "chosen on these same weeks" in text


def test_presence_line_says_whether_clean_files_have_the_field_empty():
    text = drift_cause.presence_line("file_property", 3, 100, 0, 200)
    assert "file_property" in text and "3.0% of false positives" in text
    assert "empty in every clean reference file" in text
    assert "empty in 80.0%" in drift_cause.presence_line("x", 5, 100, 40, 200)


def test_profile_reports_how_many_files_have_each_field():
    presence = {}
    fp_profile([{"file_property": ["a"]}, {}], [{}, {}, {}, {}], min_count=1, presence=presence)
    assert presence["file_property"] == (1, 2, 0, 4)
