import json
import zipfile

import numpy as np
import polars as pl
import pytest

from scripts.download_data import check_split, merge_parts, part_paths, vectorize_week, week_of


class TinyExtractor:
    dim = 2

    def process_raw_features(self, record):
        return np.array([record["value"], record["label"]], dtype=np.float32)


def record(value, week, label=0, file_type="Dot_Net"):
    return {"sha256": f"{week}-{value}", "label": label, "family": "fam" if label else None, "week_id": week - 1,
            "file_type": file_type, "first_submission_date": 0, "value": value}


NAMES = {1: "2023-09-24_2023-09-30_x.jsonl", 2: "2023-10-01_2023-10-07_x.jsonl"}


@pytest.fixture
def make_zip(tmp_path):
    def _make(weeks):
        path = tmp_path / "data.zip"
        with zipfile.ZipFile(path, "w") as zf:
            for week, records in weeks.items():
                zf.writestr(NAMES[week], "".join(json.dumps(r) + "\n" for r in records))
        return path

    return _make


def run_week(zip_path, week, parts, limit=None):
    parts.mkdir(exist_ok=True)
    return vectorize_week(zip_path, NAMES[week], parts, "Dot_Net", limit, TinyExtractor())


def test_week_numbers_match_the_config():
    assert week_of("2023-09-24_2023-09-30_Win64_train.jsonl") == 1
    assert week_of("2024-09-15_2024-09-21_Win64_train.jsonl") == 52
    assert week_of("2024-09-22_2024-09-28_Win64_test.jsonl") == 53
    assert week_of("2024-12-08_2024-12-14_Win64_test.jsonl") == 64
    with pytest.raises(ValueError):
        week_of("2023-09-25_2023-10-01_Win64_train.jsonl")


def test_rows_stay_aligned_and_in_time_order(tmp_path, make_zip):
    z = make_zip({1: [record(10, 1), record(11, 1, label=1)], 2: [record(20, 2)]})
    parts = tmp_path / "parts"
    for week in (2, 1):  # workers can finish in any order
        run_week(z, week, parts)
    merge_parts(parts, [1, 2], tmp_path / "X_train.npy", tmp_path / "meta_train.parquet")

    X, meta = np.load(tmp_path / "X_train.npy"), pl.read_parquet(tmp_path / "meta_train.parquet")
    assert X.tolist() == [[10, 0], [11, 1], [20, 0]]
    assert meta["sha256"].to_list() == ["1-10", "1-11", "2-20"]
    assert meta["family"].to_list() == [None, "fam", None]
    assert meta["week"].to_list() == [1, 1, 2]
    assert not parts.exists()
    check_split("train", tmp_path, (1, 2))
    with pytest.raises(ValueError, match="outside weeks"):
        check_split("train", tmp_path, (1, 1))


def test_other_file_types_are_dropped_before_the_limit(tmp_path, make_zip):
    z = make_zip({1: [record(1, 1, file_type="APK"), record(2, 1), record(3, 1)]})
    run_week(z, 1, tmp_path / "parts", limit=1)
    assert np.load(part_paths(tmp_path / "parts", 1)[0]).tolist() == [[2, 0]]


def test_week_without_matching_files_gives_empty_part(tmp_path, make_zip):
    run_week(make_zip({1: [record(1, 1, file_type="APK")]}), 1, tmp_path / "parts")
    assert np.load(part_paths(tmp_path / "parts", 1)[0]).shape == (0, 2)


def test_finished_week_is_not_redone(tmp_path, make_zip):
    parts = tmp_path / "parts"
    run_week(make_zip({1: [record(1, 1)]}), 1, parts)
    run_week(make_zip({1: [record(99, 1)]}), 1, parts)
    assert np.load(part_paths(parts, 1)[0]).tolist() == [[1, 0]]


@pytest.mark.parametrize("bad", [record(1, 2), record(1, 1, label=-1)])
def test_wrong_week_or_label_is_rejected(tmp_path, make_zip, bad):
    with pytest.raises(ValueError):
        run_week(make_zip({1: [bad]}), 1, tmp_path / "parts")


def test_repeated_files_are_kept_once(tmp_path, make_zip):
    z = make_zip({1: [record(1, 1), record(2, 1), record(1, 1), record(2, 1), record(3, 1)]})
    run_week(z, 1, tmp_path / "parts", limit=3)
    assert np.load(part_paths(tmp_path / "parts", 1)[0]).tolist() == [[1, 0], [2, 0], [3, 0]]


def test_file_listed_in_two_weeks_keeps_its_first_week(tmp_path, make_zip):
    again = record(10, 1) | {"week_id": 1}
    z = make_zip({1: [record(10, 1), record(11, 1)], 2: [again, record(20, 2)]})
    parts = tmp_path / "parts"
    for week in (1, 2):
        run_week(z, week, parts)
    merge_parts(parts, [1, 2], tmp_path / "X_test.npy", tmp_path / "meta_test.parquet")
    assert np.load(tmp_path / "X_test.npy")[:, 0].tolist() == [10, 11, 20]
    assert pl.read_parquet(tmp_path / "meta_test.parquet")["week"].to_list() == [1, 1, 2]
