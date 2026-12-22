"""Issue #15: the live router feed (app/web/router.py) and its /api/logs/live endpoints."""
import copy
import random
import socket
import time

import pytest

from app.web.logs import Hasher, LogStore
from app.web.router import RouterFeed, parse
from scripts.send_test_syslog import MACS, OUTSIDE, messages
from utils.config import load_config

SALT = "a-test-salt-phrase"
ROUTER_IP = "192.0.2.1"


@pytest.fixture
def settings():
    s = copy.deepcopy(load_config(seed=False)["wifi"]["router"])
    s.update(bind="127.0.0.1", port=0)  # any free port, this computer only
    return s


def test_syslog_headers_are_read_or_left_in_the_message():
    a = parse(b"<134>Dec 23 09:05:01 HomeGateway wlan[312]: STA 02:00:5e:10:00:01 associated")
    assert a == {"severity": "info", "app": "wlan", "message": "STA 02:00:5e:10:00:01 associated"}
    b = parse(b"<11>1 2026-12-23T09:05:01Z HomeGateway web - - [meta x=\"1\"] Login failed for user admin")
    assert b == {"severity": "error", "app": "web", "message": "Login failed for user admin"}
    c = parse(b"WAN link up\x00")
    assert c == {"severity": None, "app": None, "message": "WAN link up"}
    assert parse(b"<999>text")["severity"] is None  # not a priority value


def test_constructed_messages_get_the_right_event_types(settings):
    feed = RouterFeed(settings, Hasher(SALT), [ROUTER_IP])
    for line in messages(random.Random(0)):
        assert feed.handle(line.encode(), ROUTER_IP, now=1000.0)
    kinds = {}
    for e in feed.events:
        kinds[e[4]] = kinds.get(e[4], 0) + 1
    assert kinds == {"wifi connect": 17, "dhcp": 5, "wifi disconnect": 13, "login failure": 3, "attack warning": 1,
                     "router status": 1}
    alerts = {e[10] for e in feed.events if e[10]}
    assert alerts == {"login failed", "attack reported"}


def test_only_the_router_is_heard_and_addresses_are_hashed(settings):
    h = Hasher(SALT)
    feed = RouterFeed(settings, h, [ROUTER_IP])
    line = f"<132>Dec 23 09:05:01 gw wlan: STA {MACS[0]} disassociated from 192.0.2.30".encode()
    assert not feed.handle(line, "192.0.2.99")  # another computer on the network
    assert not feed.handle(b"x" * (settings["max_message_bytes"] + 1), ROUTER_IP)
    assert feed.handle(line, ROUTER_IP) and feed.handle(b"WAN link up", ROUTER_IP)
    assert feed.counts == {"received": 4, "accepted": 2, "other_sender": 1, "too_long": 1}
    first, second = feed.events
    assert first[1] == h(MACS[0]) and first[2] == h("192.0.2.30") and second[1] == "router"
    text = repr(list(feed.events)) + repr(feed.status())
    assert MACS[0] not in text and "192.0.2.30" not in text and ROUTER_IP not in text
    with pytest.raises(ValueError, match="router-ip"):
        RouterFeed(settings, h, [])


def test_the_listener_receives_udp_packets(settings):
    feed = RouterFeed(settings, Hasher(SALT), ["127.0.0.1"])
    feed.start()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for line in messages(random.Random(0))[:5]:
                s.sendto(line.encode(), ("127.0.0.1", feed.port))
        deadline = time.time() + 5
        while feed.counts["accepted"] < 5 and time.time() < deadline:
            time.sleep(0.05)
        assert feed.counts["accepted"] == 5 and feed.status()["held"] == 5
    finally:
        feed.stop()
    assert not feed.thread.is_alive()


def test_the_feed_becomes_an_upload_with_a_router_card(monkeypatch, settings):
    monkeypatch.setenv("ZERODRIFT_LOG_SALT", SALT)
    store = LogStore(load_config(seed=False))
    feed = RouterFeed(settings, store.hasher(), [ROUTER_IP])
    with pytest.raises(ValueError, match="No router messages yet"):
        store.add_live(feed)
    for i, line in enumerate(messages(random.Random(0))):
        feed.handle(line.encode(), ROUTER_IP, now=1000.0 + i)
    info = store.add_live(feed)
    assert info["live"] and info["formats"] == ["router-syslog"] and info["events"] == len(feed.events)
    card = next(c for c in store.summary(info["id"])["cards"] if c["key"] == "router")
    assert card["applies"] and card["value"] == 4 and "wifi connect 17" in card["note"]
    assert card["rows"][0] == {"device": store.hasher()(MACS[2]), "count": 12}  # the device that keeps dropping off
    assert store.events(info["id"], alert=True)["total"] == 4
    rows = repr(store.events(info["id"], limit=500)["rows"])
    assert not [a for a in [*MACS, OUTSIDE, "192.0.2.20"] if a in rows]


# ---- the HTTP API

fastapi = pytest.importorskip("fastapi")


def test_api_live_feed_on_and_off(tiny, monkeypatch):
    from fastapi.testclient import TestClient

    from app.web.server import WebDetector, create_app

    monkeypatch.setenv("ZERODRIFT_LOG_SALT", SALT)
    tiny["wifi"]["viewer"]["model"] = str(tiny["paths"]["checkpoints"]) + "/wifi/none.pt"
    tiny["wifi"]["router"].update(bind="127.0.0.1", port=0)
    web = WebDetector(tiny)
    off = TestClient(create_app(web))
    assert off.get("/api/logs/live/status").json() == {"enabled": False}
    assert off.post("/api/logs/live").status_code == 404

    app = create_app(web, ["127.0.0.1"])
    try:
        client = TestClient(app)
        status = client.get("/api/logs/live/status").json()
        assert status["enabled"] and status["port"] > 0 and status["accepted"] == 0
        assert client.post("/api/logs/live").status_code == 400  # nothing received yet
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for line in messages(random.Random(0)):
                s.sendto(line.encode(), ("127.0.0.1", status["port"]))
        deadline = time.time() + 5
        while client.get("/api/logs/live/status").json()["accepted"] < len(messages(random.Random(0))) and time.time() < deadline:
            time.sleep(0.05)
        r = client.post("/api/logs/live")
        assert r.status_code == 200, r.text
        uid = r.json()["id"]
        bodies = r.text + client.get(f"/api/logs/{uid}/summary").text + client.get(f"/api/logs/{uid}/events", params={"limit": 500}).text
        assert not [a for a in [*MACS, OUTSIDE, "127.0.0.1"] if a in bodies]
    finally:
        app.state.router.stop()
