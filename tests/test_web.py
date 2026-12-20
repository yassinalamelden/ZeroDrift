import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.web.server import WebDetector, create_app  # noqa: E402


@pytest.fixture
def client(tiny):
    return TestClient(create_app(WebDetector(tiny)))


def test_page_and_info(client):
    assert "ZeroDrift" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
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
