import polars as pl

from eval.plots import draw_all, latest
from utils.config import REPO_ROOT, load_config


def test_every_figure_is_built_from_the_saved_results(tmp_path):
    paths = draw_all(load_config(), REPO_ROOT / "results", tmp_path)
    assert len(paths) == 12
    assert all(p.read_bytes().startswith(b"\x89PNG") and p.stat().st_size > 10_000 for p in paths)


def test_latest_row_wins(tmp_path):
    path = tmp_path / "x.csv"
    pl.DataFrame({"run": ["a", "a", "b"], "file_type": ["Win64"] * 3, "v": [1, 2, 3]}).write_csv(path)
    assert latest(path, "a", "Win64")["v"] == 2
