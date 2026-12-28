"""Issue #15 part 2: the log viewer (app/web/logs.py and its /api/logs endpoints)."""
import json
import re

import pytest

from app.web.logs import Hasher, LogError, LogStore, UnknownUpload
from utils.config import load_config

SALT = "a-test-salt-phrase"
RAW = ["192.0.2.10", "192.0.2.1", "198.51.100.20", "203.0.113.66", "2001:db8::5", "02:aa:bb:cc:dd:01", "02:aa:bb:cc:dd:02"]


def zeek(log: str, fields: list[str], rows: list[list]) -> str:
    head = ["#separator \\x09", "#set_separator\t,", "#empty_field\t(empty)", "#unset_field\t-", f"#path\t{log}",
            "#fields\t" + "\t".join(fields), "#types\t" + "\t".join("string" for _ in fields)]
    return "\n".join(head + ["\t".join(map(str, r)) for r in rows] + ["#close\t2026-12-01-10-00-00"]) + "\n"


CONN = zeek("conn", ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "service", "duration",
                     "orig_bytes", "resp_bytes", "conn_state"],
            [[100.0, "Caaa", "192.0.2.10", 5000, "198.51.100.20", 80, "tcp", "http", 1.5, 300, 5000, "SF"],
             [101.0, "Cbbb", "203.0.113.66", 5001, "192.0.2.10", 22, "tcp", "-", "-", 0, 0, "S0"],
             [102.0, "Cccc", "203.0.113.66", 5002, "192.0.2.10", 23, "tcp", "-", "-", 0, 0, "REJ"]])
DNS = zeek("dns", ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "query", "qtype_name",
                   "rcode_name", "answers"],
           [[99.5, "Cddd", "192.0.2.10", 6000, "192.0.2.1", 53, "udp", "example.com", "AAAA", "NOERROR", "2001:db8::5"],
            [103.0, "Ceee", "192.0.2.10", 6001, "192.0.2.1", 53, "udp", "qzxv.example", "A", "NXDOMAIN", "-"]])
FILES = zeek("files", ["ts", "fuid", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "source", "mime_type",
                       "filename", "seen_bytes", "sha256"],
             [[100.5, "Fa", "Caaa", "192.0.2.10", 5000, "198.51.100.20", 80, "HTTP", "application/pdf", "a.pdf", 5000, "AB" * 32]])


def wifi_csv(deauths: int = 12) -> str:
    rows = ["frame.time_epoch,wlan.sa,wlan.da,wlan.fc.type_subtype,frame.len,Label"]
    rows += [f"{1000 + i * 0.1:.3f},02:aa:bb:cc:dd:01,ff:ff:ff:ff:ff:ff,0x0008,200,Normal" for i in range(20)]
    rows += [f"{1003 + i * 0.05:.3f},02:AA:BB:CC:DD:02,02:aa:bb:cc:dd:01,12,26,Deauth" for i in range(deauths)]
    rows += ["1005.000,02:aa:bb:cc:dd:01,02:aa:bb:cc:dd:02,10,26,Normal"]
    return "\n".join(rows) + "\n"


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setenv("ZERODRIFT_LOG_SALT", SALT)
    return LogStore(load_config(seed=False))


def save(tmp_path, files: dict[str, str | bytes]) -> list:
    out = []
    for name, body in files.items():
        p = tmp_path / name
        p.write_bytes(body if isinstance(body, bytes) else body.encode())
        out.append((name, p))
    return out


def test_zeek_tsv_logs_become_one_table_with_alerts_and_links(store, tmp_path):
    info = store.add(save(tmp_path, {"conn.log": CONN, "dns.log": DNS, "files.log": FILES}))
    assert info["formats"] == ["zeek-tsv"] and info["events"] == 6 and info["logs"] == {"conn": 3, "dns": 2, "files": 1}
    assert info["warnings"] == []
    rows = store.events(info["id"], limit=10)["rows"]
    assert [r["ts"] for r in rows] == sorted(r["ts"] for r in rows)
    alerts = {r["log"]: r["alert"] for r in rows if r["alert"]}
    assert alerts == {"conn": "failed connection", "dns": "DNS failure"}
    assert len([r for r in rows if r["alert"] == "failed connection"]) == 2
    file = next(r for r in rows if r["log"] == "files")
    assert file["sha256"] == "ab" * 32 and file["uid"] == "Caaa"
    # the detail pane links the file to the connection that carried it
    assert {r["log"] for r in store.events(info["id"], uid_filter="Caaa")["rows"]} == {"conn", "files"}
    cards = {c["key"]: c for c in store.summary(info["id"])["cards"]}
    assert cards["failed"]["value"] == 2 and cards["dns"]["value"] == 1
    assert not cards["bursts"]["applies"]  # Zeek logs have no 802.11 frames


def test_zeek_json_lines_old_and_new_files_fields(store, tmp_path):
    lines = [
        {"_path": "conn", "ts": "2025-12-01T10:00:00.5Z", "uid": "C1", "id.orig_h": "192.0.2.10", "id.resp_h": "198.51.100.20",
         "id.resp_p": 443, "proto": "tcp", "service": "ssl", "conn_state": "RSTO", "orig_bytes": 10, "resp_bytes": 20},
        {"ts": 1764583201.0, "uid": "C2", "id.orig_h": "192.0.2.10", "id.resp_h": "192.0.2.1", "query": "x.example",
         "qtype_name": "A", "rcode_name": "NOERROR", "answers": ["198.51.100.20"]},
        {"ts": 1764583202.0, "fuid": "F1", "conn_uids": ["C1"], "tx_hosts": ["198.51.100.20"], "rx_hosts": ["192.0.2.10"],
         "source": "HTTP", "mime_type": "text/plain", "seen_bytes": 12, "md5": "0" * 32},
    ]
    info = store.add(save(tmp_path, {"zeek.json": "\n".join(json.dumps(x) for x in lines) + "\nnot json\n"}))
    assert info["formats"] == ["zeek-json"] and info["logs"] == {"conn": 1, "dns": 1, "files": 1}
    assert any("1 malformed lines skipped" in w for w in info["warnings"])
    assert any("no sha256" in w for w in info["warnings"])  # the hint for turning SHA-256 on in Zeek
    rows = store.events(info["id"])["rows"]
    conn, dns, files = (next(r for r in rows if r["log"] == k) for k in ("conn", "dns", "files"))
    assert conn["ts"] == pytest.approx(1764583200.5) and conn["alert"] == "failed connection"
    assert files["uid"] == "C1" and files["device"] == conn["device"] and files["peer"] == conn["peer"]
    assert "198.51.100.20" not in dns["detail"] and conn["peer"] in dns["detail"]  # answers are hashed too


def test_wireshark_csv_frames_and_disconnect_bursts(store, tmp_path):
    info = store.add(save(tmp_path, {"deauth.csv": wifi_csv(12)}))
    assert info["formats"] == ["wireshark-csv"] and info["events"] == 33
    assert set(info["event_types"]) == {"beacon", "deauthentication", "disassociation"}
    flagged = store.events(info["id"], alert=True, limit=100)["rows"]
    assert len(flagged) == 12 and {r["event_type"] for r in flagged} == {"deauthentication"}
    assert len({r["device"] for r in flagged}) == 1  # upper and lower case MACs are one device
    bursts = next(c for c in store.summary(info["id"])["cards"] if c["key"] == "bursts")
    assert bursts["applies"] and bursts["value"] == 1 and bursts["rows"][0]["count"] == 12
    assert "dataset label Deauth" in flagged[0]["detail"]
    # under the threshold: no burst
    quiet = store.add(save(tmp_path, {"quiet.csv": wifi_csv(5)}))
    assert store.events(quiet["id"], alert=True)["total"] == 0


def files_log(hashes: list[str | None]) -> str:
    rows = [[200.0 + i, f"F{i}", f"Cf{i}", "192.0.2.10", 5000 + i, "198.51.100.20", 80, "HTTP", "application/x-dosexec",
             f"f{i}.exe", 1000, sha or "-"] for i, sha in enumerate(hashes)]
    return zeek("files", ["ts", "fuid", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "source", "mime_type",
                          "filename", "seen_bytes", "sha256"], rows)


def test_file_hashes_get_verdicts_and_flagged_files_become_alerts(monkeypatch, tmp_path):
    monkeypatch.setenv("ZERODRIFT_LOG_SALT", SALT)
    bad, good, unknown = "aa" * 32, "bb" * 32, "cc" * 32
    known = {bad: {"flagged": True, "probability": 0.97}, good: {"flagged": False, "probability": 0.02}}
    store = LogStore(load_config(seed=False), lookup=lambda sha: known.get(sha))
    info = store.add(save(tmp_path, {"files.log": files_log([bad.upper(), good, unknown, None])}))
    res = store.files(info["id"])
    assert res["available"] and res["total"] == 4
    assert res["counts"] == {"flagged": 1, "not flagged": 1, "unknown": 1, "no hash": 1}
    status = {f["sha256"]: f["status"] for f in res["files"]}
    assert status == {bad: "flagged", good: "not flagged", unknown: "unknown", None: "no hash"}  # hashes are lower-cased
    assert next(f for f in res["files"] if f["sha256"] == bad)["verdict"]["probability"] == 0.97
    # the flagged file is an alert: its device sorts first and its event shows under "alerts only"
    alerts = store.events(info["id"], alert=True)["rows"]
    assert [r["sha256"] for r in alerts] == [bad] and alerts[0]["alert"] == "flagged by ZeroDrift"
    card = next(c for c in store.summary(info["id"])["cards"] if c["key"] == "files")
    assert card["applies"] and card["value"] == 1 and "2 of 3 files" in card["note"]
    # no model on the server: the files are listed, but nothing is looked up
    plain = LogStore(load_config(seed=False))
    info = plain.add(save(tmp_path, {"files.log": files_log([bad])}))
    assert plain.files(info["id"])["counts"]["unknown"] == 1 and not plain.files(info["id"])["available"]
    assert plain.events(info["id"], alert=True)["total"] == 0
    assert not next(c for c in plain.summary(info["id"])["cards"] if c["key"] == "files")["applies"]


def test_files_log_without_sha256_warns_how_to_turn_it_on(store, tmp_path):
    info = store.add(save(tmp_path, {"files.log": files_log([None, None])}))
    assert any("no sha256 values" in w and "hash-all-files" in w for w in info["warnings"])
    assert store.files(info["id"])["counts"]["no hash"] == 2


@pytest.mark.parametrize("name,body,message", [
    ("notes.csv", "a,b,c\n1,2,3\n", "unsupported format"),
    ("prog.exe", b"MZ\x90\x00\x03\x00\x00\x00", "binary file"),
    ("cap.pcap", b"\xd4\xc3\xb2\xa1\x02\x00\x04\x00\x00\x00", "binary file"),
    ("empty.log", "\n\n", "empty"),
    ("rows.log", "#separator \\x09\n1\t2\n", "#fields"),
])
def test_unsupported_and_binary_files_are_refused(store, tmp_path, name, body, message):
    with pytest.raises(LogError, match=message):
        store.add(save(tmp_path, {name: body}))


def test_filters_paging_delete_expiry_and_eviction(store, tmp_path):
    info = store.add(save(tmp_path, {"conn.log": CONN, "dns.log": DNS, "files.log": FILES}))
    uid = info["id"]
    scanner = store.events(uid, alert=True, log="conn")["rows"][0]["device"]
    assert store.events(uid, device=scanner)["total"] == 2
    assert store.events(uid, protocol="dns")["total"] == 2
    assert store.events(uid, q="nxdomain")["total"] == 1
    assert store.events(uid, start=100.0, end=101.0)["total"] == 3
    page = store.events(uid, offset=4, limit=4)
    assert page["total"] == 6 and len(page["rows"]) == 2 and page["rows"][0]["id"] == 4
    for bad in ({"limit": 0}, {"limit": 501}, {"offset": -1}):
        with pytest.raises(LogError):
            store.events(uid, **bad)
    tl = store.timeline(uid, buckets=10)
    assert sum(sum(lane["counts"]) for lane in tl["lanes"]) == 6 and len(tl["lanes"][0]["counts"]) == 10
    assert tl["lanes"][0]["device"] == scanner  # the device with alerts gets the first lane

    store.delete(uid)
    with pytest.raises(UnknownUpload):
        store.events(uid)

    clock = [0.0]
    store.now = lambda: clock[0]
    a = store.add(save(tmp_path, {"conn.log": CONN}))["id"]
    clock[0] = 31 * 60  # idle longer than ttl_minutes
    with pytest.raises(UnknownUpload):
        store.summary(a)
    ids = []
    for i in range(4):  # max_sessions is 3: the least recently used upload goes
        clock[0] += 1
        ids.append(store.add(save(tmp_path, {"conn.log": CONN}))["id"])
    assert list(store.items) == ids[1:]


def test_hasher_is_stable_keyed_and_scrubs_text():
    h, other = Hasher(SALT), Hasher("another-salt-phrase")
    assert h("02:AA:BB:CC:DD:01") == h("02-aa-bb-cc-dd-01") == h(" 02:aa:bb:cc:dd:01 ")
    assert re.fullmatch(r"dev-[0-9a-f]{8}", h("192.0.2.10")) and h("192.0.2.10") != other("192.0.2.10")
    assert h("-") is None and h(None) is None
    out = h.scrub("A 192.0.2.10, AAAA 2001:db8::5, MAC 02:aa:bb:cc:dd:01, at 10:00")
    assert not any(raw in out for raw in RAW) and out.count("dev-") == 3


def test_without_the_salt_each_server_run_makes_its_own(monkeypatch, tmp_path):
    monkeypatch.delenv("ZERODRIFT_LOG_SALT", raising=False)
    a, b = LogStore(load_config(seed=False)), LogStore(load_config(seed=False))
    assert not a.salt_from_env and len(a.salt) == 64 and a.salt != b.salt
    devices = [s.events(s.add(save(tmp_path, {"conn.log": CONN}))["id"])["rows"][0]["device"] for s in (a, b)]
    assert devices[0] != devices[1]  # same address, different run: a different name
    monkeypatch.setenv("ZERODRIFT_LOG_SALT", SALT)
    c, d = LogStore(load_config(seed=False)), LogStore(load_config(seed=False))
    assert c.salt_from_env and c.hasher()("192.0.2.10") == d.hasher()("192.0.2.10")


def test_samples_are_listed_and_loaded_by_name_only(store, tmp_path):
    from scripts.make_sample_logs import constructed

    constructed(tmp_path / "samples" / "zeek-constructed", seed=0)
    store.v = {**store.v, "sample_dir": str(tmp_path / "samples")}
    [sample] = store.samples()
    assert sample["name"] == "zeek-constructed" and sample["files"] == ["conn.log", "dns.log", "files.log"]
    assert "Constructed sample" in sample["note"]
    assert "made-up names" in sample["note"]
    info = store.add_sample("zeek-constructed")
    assert info["sample"] and info["logs"]["files"] == 3
    cards = {c["key"]: c["value"] for c in store.summary(info["id"])["cards"]}
    assert cards["failed"] == 120 and cards["dns"] == 40
    for bad in ("../samples", "nope"):
        with pytest.raises(UnknownUpload):
            store.add_sample(bad)


def test_the_sample_carries_one_caught_and_one_missed_real_hash(tmp_path):
    from scripts.make_sample_logs import constructed, real_hashes

    def f(split, row, outcome, family="fam"):
        return {"split": split, "row": row, "outcome": outcome, "family": family, "sha256": f"{outcome}{split}{row}"}
    files = {"test:1": f("test", 1, "caught"), "challenge:9": f("challenge", 9, "missed"),
             "challenge:3": f("challenge", 3, "caught"), "challenge:2": f("challenge", 2, "caught", None),
             "challenge:12": f("challenge", 12, "missed")}
    (tmp_path / "explorer.json").write_text(json.dumps({"files": files}))
    real = real_hashes(tmp_path / "explorer.json")
    assert real == {"caught": "caughtchallenge3", "missed": "missedchallenge9"}  # challenge files with a family, lowest row
    assert real_hashes(tmp_path / "missing.json") is None
    constructed(tmp_path / "s", seed=0, real=real)
    text = (tmp_path / "s" / "files.log").read_text()
    assert "caughtchallenge3" in text and "missedchallenge9" in text
    assert "real EMBER2024 challenge files" in (tmp_path / "s" / "README.txt").read_text()


# ---- the HTTP API and the page

fastapi = pytest.importorskip("fastapi")


@pytest.fixture
def client(tiny, monkeypatch):
    from fastapi.testclient import TestClient

    from app.web.server import WebDetector, create_app

    monkeypatch.setenv("ZERODRIFT_LOG_SALT", SALT)
    tiny["wifi"]["viewer"]["model"] = str(tiny["paths"]["checkpoints"]) + "/wifi/none.pt"  # no Wi-Fi model in these tests
    return TestClient(create_app(WebDetector(tiny)))


def test_api_round_trip_without_raw_addresses(client):
    files = [("files", ("conn.log", CONN)), ("files", ("dns.log", DNS)), ("files", ("files.log", FILES)),
             ("files", ("deauth.csv", wifi_csv()))]
    r = client.post("/api/logs", files=files)
    assert r.status_code == 200, r.text
    info = r.json()
    assert info["formats"] == ["wireshark-csv", "zeek-tsv"] and info["events"] == 39
    uid = info["id"]
    bodies = [r.text, client.get(f"/api/logs/{uid}/summary").text, client.get(f"/api/logs/{uid}/timeline").text,
              client.get(f"/api/logs/{uid}/events", params={"limit": 500}).text,
              client.get(f"/api/logs/{uid}/events", params={"conn": "Caaa"}).text]
    for body in bodies:
        lowered = body.lower()
        assert not [raw for raw in RAW if raw.lower() in lowered], body[:300]
    assert client.get(f"/api/logs/{uid}/events", params={"limit": 501}).status_code == 400
    assert client.get(f"/api/logs/{uid}/events", params={"alert": True}).json()["total"] == 2 + 1 + 12
    assert client.delete(f"/api/logs/{uid}").status_code == 200
    assert client.get(f"/api/logs/{uid}/summary").status_code == 404
    assert client.delete(f"/api/logs/{uid}").status_code == 404


def test_api_limits_and_errors(client, monkeypatch):
    logs = client.app.state.logs
    logs.max_bytes = 700
    # refused from its Content-Length, before the body is read
    assert client.post("/api/logs", files=[("files", ("big.log", "x" * 100_000))]).status_code == 413
    # each file is under the limit but together they are over: stopped while the files are copied
    assert len(CONN) < logs.max_bytes < 2 * len(CONN)
    assert client.post("/api/logs", files=[("files", ("a.log", CONN)), ("files", ("b.log", CONN))]).status_code == 413
    client.app.state.logs.max_bytes = 10 * 1024 * 1024
    r = client.post("/api/logs", files=[("files", ("notes.csv", "a,b\n1,2\n"))])
    assert r.status_code == 400 and "unsupported format" in r.json()["detail"]
    assert client.post("/api/logs", files=[]).status_code == 400
    assert client.get("/api/logs/nope/summary").status_code == 404
    assert client.post("/api/logs/samples/..%2F..%2Fconfigs").status_code == 404


def test_api_files_match_the_explorer_verdicts(client):
    web_meta = client.get("/api/samples", params={"kind": "any file"}).json()
    known = web_meta[:2]
    hashes = [f["sha256"] for f in known] + ["dd" * 32]
    r = client.post("/api/logs", files=[("files", ("files.log", files_log(hashes)))])
    assert r.status_code == 200, r.text
    res = client.get(f"/api/logs/{r.json()['id']}/files").json()
    assert res["available"] and res["counts"]["unknown"] == 1
    for f in known:
        row = next(x for x in res["files"] if x["sha256"] == f["sha256"].lower())
        explorer = client.get(f"/api/file/{f['split']}/{f['row']}").json()
        v = row["verdict"]
        assert (v["split"], v["row"]) == (f["split"], f["row"])
        assert v["flagged"] == explorer["flagged"] and v["outcome"] == explorer["outcome"]
        assert v["probability"] == pytest.approx(explorer["probability"])
        assert row["status"] == ("flagged" if explorer["flagged"] else "not flagged")
    assert "192.0.2.10" not in client.get(f"/api/logs/{r.json()['id']}/files").text
    assert client.get("/api/logs/nope/files").status_code == 404


def test_logs_page_assets_and_links(client):
    page = client.get("/logs")
    assert page.status_code == 200 and "Drop a network log." in page.text
    for path in ("/static/css/logs.css", "/static/js/logs.js"):
        assert client.get(path).status_code == 200, path
    assert 'href="/logs"' in client.get("/").text and 'href="/logs"' in client.get("/explorer").text
    assert isinstance(client.get("/api/logs/samples").json(), list)


# ---- the Wi-Fi model scoring uploaded frames (app/web/wifi_model.py)

def frames_csv(n: int = 400, addresses: bool = True, drop: tuple = ()) -> str:
    """Wireshark-style frames in the dataset's format: normal traffic, then deauthentication frames (5 a second,
    under the burst rule, so only the model flags them)."""
    import numpy as np

    rng = np.random.default_rng(1)
    cols = ["frame.time_epoch", "wlan.fc.type_subtype", "frame.len", "wlan.fc.retry", "radiotap.dbm_antsignal", "Label"]
    if addresses:
        cols.insert(1, "wlan.sa")
    cols = [c for c in cols if c not in drop]
    rows = [",".join(cols)]
    for i in range(n):
        attack = i >= n // 2
        v = {"frame.time_epoch": f"{1000 + i * 0.2:.3f}", "wlan.sa": "02:aa:bb:cc:dd:09" if attack else "02:aa:bb:cc:dd:01",
             "wlan.fc.type_subtype": "0x000c" if attack else str(rng.choice(["0x0028", "0x0008"])),
             "frame.len": str(26 if attack else int(rng.integers(60, 1500))), "wlan.fc.retry": "False",
             "radiotap.dbm_antsignal": str(-40 if attack else -60), "Label": "Deauth" if attack else "Normal"}
        rows.append(",".join(v[c] for c in cols))
    return "\n".join(rows) + "\n"


@pytest.fixture
def scorer(tmp_path):
    """A small Wi-Fi checkpoint in the format train/train_wifi.py saves, trained a few steps to tell the two apart."""
    import io as _io

    import polars as pl
    import torch

    from app.web.wifi_model import WifiScorer
    from data.wifi import Featurizer
    from models.wifi_mlp import WifiMLP

    df = pl.read_csv(_io.StringIO(frames_csv()), infer_schema=False)
    y = torch.tensor((df["Label"] == "Deauth").cast(pl.Int64).to_numpy())
    f = Featurizer.fit(df.drop("Label", "frame.time_epoch", "wlan.sa"), max_categories=8)
    x = torch.from_numpy(f.transform(df))
    torch.manual_seed(0)
    model = WifiMLP(x.shape[1], 2, [16, 8], 0.0)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(60):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    path = tmp_path / "mlp.pt"
    torch.save({"classes": ["Normal", "Deauth"], "featurizer": f, "threshold": 0.5, "features": f.names(),
                "state": model.state_dict(), "block_dims": [16, 8], "dropout": 0.0}, path)
    return WifiScorer(path)


def test_wifi_frames_are_scored_and_flagged_frames_become_alerts(monkeypatch, tmp_path, scorer):
    import io as _io

    import polars as pl
    import torch

    monkeypatch.setenv("ZERODRIFT_LOG_SALT", SALT)
    store = LogStore(load_config(seed=False), scorer=scorer)
    info = store.add(save(tmp_path, {"frames.csv": frames_csv()}))
    assert info["model_threshold"] == 0.5 and info["warnings"] == []
    e = store.get(info["id"]).events.sort("ts")
    # the same numbers as running the model by hand on the featurized frames
    df = pl.read_csv(_io.StringIO(frames_csv()), infer_schema=False)
    with torch.no_grad():
        p = torch.softmax(scorer.model(torch.from_numpy(scorer.featurizer.transform(df))), dim=-1)
    assert e["score"].to_numpy() == pytest.approx((1 - p[:, 0]).numpy(), abs=1e-6)
    assert set(e["predicted"]) == {"Deauth"} and e["label"].to_list() == df["Label"].to_list()
    flagged = e.filter(pl.col("score") > 0.5)
    assert flagged.height and (flagged["alert"] == "Wi-Fi model: Deauth").all()
    assert e.filter(pl.col("score") <= 0.5)["alert"].is_null().all()
    card = next(c for c in store.summary(info["id"])["cards"] if c["key"] == "model")
    assert card["applies"] and card["value"] == flagged.height
    attack_rate = (e.filter(pl.col("label") == "Deauth")["score"] > 0.5).mean()
    assert f"attack frames flagged {attack_rate:.1%}" in card["note"] and "untested" in card["note"]
    assert not [raw for raw in RAW if raw in json.dumps(store.events(info["id"], limit=500)["rows"])]


def test_wifi_csv_without_the_model_columns_or_addresses(monkeypatch, tmp_path, scorer):
    monkeypatch.setenv("ZERODRIFT_LOG_SALT", SALT)
    store = LogStore(load_config(seed=False), scorer=scorer)
    # too few of the model's columns: shown, not scored, and the page says why
    thin = store.add(save(tmp_path, {"thin.csv": frames_csv(drop=("frame.len", "wlan.fc.retry", "radiotap.dbm_antsignal"))}))
    assert any("columns the Wi-Fi model reads" in w for w in thin["warnings"])
    assert store.get(thin["id"]).events["score"].is_null().all()
    assert not next(c for c in store.summary(thin["id"])["cards"] if c["key"] == "model")["applies"]
    # no 802.11 addresses (like the WPA3 Attacks Dataset's CSVs): one lane for all frames, still scored
    bare = store.add(save(tmp_path, {"bare.csv": frames_csv(addresses=False)}))
    assert any("no 802.11 address fields" in w for w in bare["warnings"])
    assert bare["devices"] == 1 and store.get(bare["id"]).events["score"].is_not_null().all()
    assert [l["device"] for l in store.timeline(bare["id"])["lanes"]] == ["all frames"]
    # the server reads a temporary copy of each upload: warnings must name the file as uploaded
    for upload, body in (("capture.csv", frames_csv(addresses=False)),
                         ("thin_capture.csv", frames_csv(drop=("frame.len", "wlan.fc.retry")))):
        tmp = tmp_path / "zd-log-x1y2z3"
        tmp.write_text(body, encoding="utf-8")
        warnings = store.add([(upload, tmp)])["warnings"]
        assert warnings and all(w.startswith(f"{upload}:") or w.startswith(f"{upload} ") for w in warnings), warnings
        assert not any("zd-log-" in w for w in warnings)
    # no model on the server: frames are shown without scores
    plain = LogStore(load_config(seed=False))
    info = plain.add(save(tmp_path, {"frames.csv": frames_csv()}))
    assert plain.get(info["id"]).events["score"].is_null().all() and info["model_threshold"] is None
