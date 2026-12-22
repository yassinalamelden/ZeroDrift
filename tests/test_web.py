import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.web import site_data  # noqa: E402
from app.web.server import WebDetector, create_app  # noqa: E402
from utils.config import REPO_ROOT, load_config  # noqa: E402


@pytest.fixture
def client(tiny):
    return TestClient(create_app(WebDetector(tiny)))


def test_pages_assets_and_info(client):
    assert "Malware drifts." in client.get("/").text
    assert "Pick a file. See what the model decided." in client.get("/explorer").text
    for path in ("/static/css/site.css", "/static/css/explorer.css", "/static/js/common.js", "/static/js/charts.js",
                 "/static/js/map.js", "/static/js/home.js", "/static/js/explorer.js", "/static/img/favicon.svg",
                 "/static/fonts/space-grotesk-latin-400-normal.woff2", "/static/fonts/jetbrains-mono-latin-400-normal.woff2"):
        assert client.get(path).status_code == 200, path
    # the tiny stand-in has no results/ CSVs: the story page data says so instead of crashing the server
    assert client.get("/api/site").status_code == 503
    info = client.get("/api/info").json()
    assert info["file_type"] == "Dot_Net" and info["has_lgbm"] and not info["has_map"]
    assert {s["title"] for s in info["stories"]} <= {"The worst miss", "A near miss", "Evasive, but caught", "A false alarm"}
    assert client.get("/api/map").json() is None


def test_a_file_has_both_models_and_neighbours(client):
    f = client.get("/api/file/test/0").json()
    assert f["split"] == "test" and f["row"] == 0 and len(f["neighbours"]) == 8
    assert f["outcome"] in ("caught", "missed", "false alarm", "correct")
    assert f["flagged"] == (f["probability"] > f["threshold"]) and "lgbm" in f
    assert client.get("/api/file/train/0").status_code == 404
    assert client.get("/api/file/test/999999").status_code == 400


def test_random_moves_to_the_split_that_has_the_kind(client):
    f = client.get("/api/random", params={"split": "challenge", "kind": "clean files"}).json()
    assert f["split"] == "test" and f["truth"] == 0
    assert client.get("/api/random", params={"kind": "everything"}).status_code == 400


def test_search_whatif_and_record(client):
    assert all(r["family"] == "alpha" for r in client.get("/api/search", params={"q": "Alpha"}).json())
    assert client.get("/api/search", params={"q": "ab"}).json() == []
    low, high = (client.get("/api/whatif", params={"fpr": f, "split": "test", "row": 0}).json() for f in (0.001, 0.1))
    assert low["challenge_detection"] <= high["challenge_detection"] and low["threshold"] >= high["threshold"]
    assert "file_flagged" in low
    assert client.post("/api/record", json={"text": "not json"}).status_code == 400


def test_samples_are_real_files_of_the_kind_asked(client):
    mix = client.get("/api/samples", params={"seed": 3}).json()
    assert 0 < len(mix) <= 10 and mix == client.get("/api/samples", params={"seed": 3}).json()
    assert {f["split"] for f in mix} <= {"test", "challenge"} and len({(f["split"], f["row"]) for f in mix}) == len(mix)
    for f in client.get("/api/samples", params={"kind": "missed malware"}).json():
        assert f["truth"] == 1 and f["outcome"] == "missed"
    for f in client.get("/api/samples", params={"kind": "clean files"}).json():
        assert f["truth"] == 0
    assert client.get("/api/samples", params={"kind": "everything"}).status_code == 400


def test_hero_files_are_flagged_as_their_box_says(tiny):
    web = WebDetector(tiny)
    for f in web.hero():
        assert f["split"] == "challenge" and f["truth"] == 1 and f["family"]
        if f["label"] == "FLAGGED":
            assert f["flagged"] and f["lgbm"]["flagged"]
        else:
            assert not f["flagged"] and f["lgbm"]["flagged"]


@pytest.mark.skipif(not (REPO_ROOT / "results" / "zerodrift.csv").exists(), reason="needs the committed results/")
def test_site_numbers_come_from_the_results_csvs():
    import polars as pl

    site = site_data.build(load_config())
    zd = pl.read_csv(REPO_ROOT / "results" / "zerodrift.csv")
    for file_type, table in site["results"].items():
        row = zd.filter(pl.col("file_type") == file_type).row(-1, named=True)
        for r in table["rows"]:
            assert r["values"]["zerodrift"] == pytest.approx(row[r["key"]])
        for r in table["rows"]:
            best = max(r["values"], key=r["values"].get)
            assert r["winner"] == best
    for w in site["weekly"].values():
        total = [a + b for a, b in zip(w["models"]["zerodrift"]["tpr_at_1fpr"], w["models"]["lgbm"]["tpr_at_1fpr"])]
        assert w["dip_week"] == w["weeks"][total.index(min(total))]
    summary = pl.read_csv(REPO_ROOT / "results" / "continual_summary.csv")
    frozen = summary.filter((pl.col("run") == "frozen") & (pl.col("period") == "after")).row(0, named=True)
    assert site["continual"]["frozen"]["fpr"] == pytest.approx(frozen["fpr_mean"])
    assert 0 < site["drift_cause"]["fraction_removed"] < 1
