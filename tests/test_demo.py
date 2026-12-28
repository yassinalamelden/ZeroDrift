import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from app.demo import KINDS, Detector, build_ui, map_figure, neighbour_table, sigmoid, verdict
from data.dataset import load_split


@pytest.fixture
def det(tiny):
    return Detector(tiny, "zerodrift")


def test_kinds_split_the_files_at_the_threshold(det):
    for split in ("test", "challenge"):
        n = len(det.splits[split].y)
        assert len(det.candidates(split, "any file")) == n
        assert len(det.candidates(split, "malware")) + len(det.candidates(split, "clean files")) == n
        assert len(det.candidates(split, "caught malware")) + len(det.candidates(split, "missed malware")) == len(det.candidates(split, "malware"))
    assert not len(det.candidates("challenge", "false alarms"))
    with pytest.raises(ValueError):
        det.candidates("test", "everything")
    assert len(KINDS) == 6


def test_a_row_and_its_raw_features_get_the_same_score(det):
    row = int(det.candidates("test", "malware")[0])
    res = det.explain_row("test", row)
    again = det.score_features(det.splits["test"].X[row])
    assert res.logit == pytest.approx(again.logit, abs=1e-4)
    assert res.flagged == (res.logit > det.threshold) and res.probability == pytest.approx(sigmoid(res.logit))
    assert len(res.neighbours) == 8 and res.neighbours["similarity"].is_sorted(descending=True)
    with pytest.raises(ValueError):
        det.explain_row("test", len(det.splits["test"].y))
    with pytest.raises(ValueError):
        det.score_features(np.zeros(3))


def test_verdict_says_what_happened(det):
    missed = det.candidates("challenge", "missed malware")
    caught = det.candidates("challenge", "caught malware")
    for rows, word in ((missed, "missed"), (caught, "caught")):
        if len(rows):
            row = int(rows[0])
            assert f"**Result:** {word}" in verdict(det, det.explain_row("challenge", row), "challenge", row)


def test_neighbour_table_keeps_rows_and_columns(det):
    res = det.explain_row("test", 0)
    table = neighbour_table(res)
    assert list(table.columns) == res.neighbours.columns and len(table) == len(res.neighbours)
    assert table["similarity"].tolist() == res.neighbours["similarity"].to_list()


def test_bad_records_are_refused(det):
    for text in ("", "not json", "[1, 2]", '{"label": 1}', "x" * 6_000_000):
        with pytest.raises(ValueError):
            det.score_record(text)
    assert json.loads(det.example_record())["file_type"] == "Dot_Net"


def test_map_needs_the_map_file(tiny):
    det = Detector(tiny, "zerodrift")
    assert det.map is None and map_figure(det, det.explain_row("test", 0)) is None

    train = load_split(tiny, "train")
    rng = np.random.default_rng(0)
    rows = np.arange(0, len(train.y), 3)
    path = Path(tiny["paths"]["results"]) / "embedding_map" / "Dot_Net" / "zerodrift.csv"
    path.parent.mkdir(parents=True)
    pl.DataFrame({"split": "train", "row": rows, "label": train.y[rows], "family": None, "group": "benign",
                  "x": rng.normal(size=len(rows)), "y": rng.normal(size=len(rows))}).write_csv(path)
    det = Detector(tiny, "zerodrift")
    res = det.explain_row("test", 0)
    assert res.position is not None and map_figure(det, res) is not None


def test_the_page_builds(det):
    assert build_ui(det, "summary") is not None


def test_signed_programs_can_be_featurized():
    """thrember reads a signature's certificates with certs[:-1]; signify 0.8+ returns a store that cannot be
    sliced, so turning any signed program into a record failed (requirements.txt pins signify below 0.8)."""
    from signify.x509.context import CertificateStore

    certs = CertificateStore(["root", "leaf"])
    assert certs[:-1] == ["root"]
