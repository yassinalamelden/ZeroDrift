"""Issue #15: a live feed from the home router, by syslog. Off unless the server starts with --syslog.

    python -m app.web.server --syslog --router-ip 192.168.1.1     # then set the router's remote log server to this PC

The router sends its log lines over UDP (syslog, port wifi.router.port). This module listens in a background thread
and keeps the last wifi.router.max_events messages in memory. It accepts packets only from the addresses given with
--router-ip, drops anything longer than wifi.router.max_message_bytes, and hashes every MAC and IP address inside a
message as soon as it arrives, with the same key as the uploads, so a device keeps its name across the feed and the
logs. Other names in a message (the Wi-Fi network's name, device host names) are kept as sent. Nothing is
written to disk. The /logs page turns the messages into an upload ("Open live feed").

Router firmware writes its own messages, so the event types come from the regular expressions in wifi.router.rules
(first match wins). They are a starting point for ISP routers (Huawei, ZTE): check them against real lines from the
router, which the page shows as each event's detail. Times are when this server received a message, because home
routers' clocks are often wrong.
"""
from __future__ import annotations

import re
import socket
import threading
import time
from collections import deque

import polars as pl

from app.web.logs import EXTRA, IPV4, IPV6, MAC, SCHEMA, Hasher

SEVERITY = ["emergency", "alert", "critical", "error", "warning", "notice", "info", "debug"]
PRI = re.compile(r"^<(\d{1,3})>")
RFC5424 = re.compile(r"^1 \S+ \S+ (\S+) \S+ \S+ (?:-|(?:\[[^\]]*\])+) ?(.*)$", re.S)  # version ts host app pid msgid sd
RFC3164 = re.compile(r"^[A-Z][a-z]{2} +\d{1,2} \d{2}:\d{2}:\d{2} \S+ ([^:\[\s]+)(?:\[\d+\])?: ?(.*)$", re.S)
ROUTER = "router"  # the device of a message that names no address


def parse(raw: bytes) -> dict:
    """A syslog packet as {severity, app, message}. Headers it cannot read are left in the message."""
    text = raw.decode("utf-8", "replace").replace("\x00", "").strip()
    severity, app = None, None
    m = PRI.match(text)
    if m and int(m.group(1)) <= 191:
        severity = SEVERITY[int(m.group(1)) % 8]
        text = text[m.end():]
    for pattern in (RFC5424, RFC3164):
        h = pattern.match(text)
        if h:
            app, text = (None if h.group(1) == "-" else h.group(1)), h.group(2)
            break
    return {"severity": severity, "app": app, "message": text.strip()}


class Rules:
    """wifi.router.rules: [{match: regex, event: name, alert: optional text}], tried in order."""

    def __init__(self, rules: list[dict]):
        self.rules = [(re.compile(r["match"], re.I), r["event"], r.get("alert")) for r in rules]

    def __call__(self, message: str) -> tuple[str, str | None]:
        for pattern, event, alert in self.rules:
            if pattern.search(message):
                return event, alert
        return "router message", None


def addresses(message: str) -> list[str]:
    """MAC addresses first (they name Wi-Fi devices), then IPv4 and IPv6, in order of appearance."""
    out = []
    for pattern in (MAC, IPV4, IPV6):
        out += [m.group() for m in pattern.finditer(message) if m.group().strip(":")]
    return list(dict.fromkeys(out))


class RouterFeed:
    def __init__(self, settings: dict, hasher: Hasher, allow: list[str]):
        self.s = settings
        self.allow = {a.strip() for a in allow if a.strip()}
        if not self.allow:
            raise ValueError("The router feed needs the router's address: --router-ip 192.168.1.1 (yours may differ)")
        self.h = hasher
        self.rules = Rules(settings["rules"])
        self.events: deque[tuple] = deque(maxlen=settings["max_events"])
        self.counts = {"received": 0, "accepted": 0, "other_sender": 0, "too_long": 0}
        self.last: float | None = None
        self.started: float | None = None
        self.sock: socket.socket | None = None
        self.thread: threading.Thread | None = None
        self.stopping = threading.Event()

    # -- one packet
    def handle(self, data: bytes, sender: str, now: float | None = None) -> bool:
        self.counts["received"] += 1
        if sender not in self.allow:
            self.counts["other_sender"] += 1
            return False
        if len(data) > self.s["max_message_bytes"]:
            self.counts["too_long"] += 1
            return False
        now = time.time() if now is None else now
        p = parse(data)
        event, alert = self.rules(p["message"])
        found = addresses(p["message"])
        device = self.h(found[0]) if found else ROUTER
        peer = self.h(found[1]) if len(found) > 1 else None
        bits = [p["severity"], p["app"], self.h.scrub(p["message"])[:300]]
        self.events.append((now, device, peer, "syslog", event, " · ".join(b for b in bits if b), "router", None, None,
                            None, alert))
        self.counts["accepted"] += 1
        self.last = now
        return True

    # -- the listener thread
    def start(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.s["bind"], self.s["port"]))
        self.sock.settimeout(0.5)
        self.started = time.time()
        self.thread = threading.Thread(target=self._run, name="router-syslog", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self.stopping.is_set():
            try:
                data, (sender, _) = self.sock.recvfrom(self.s["max_message_bytes"] + 1)
            except (socket.timeout, OSError):
                continue
            self.handle(data, sender)

    def stop(self) -> None:
        self.stopping.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        if self.sock is not None:
            self.sock.close()

    @property
    def port(self) -> int | None:
        return self.sock.getsockname()[1] if self.sock is not None else None

    # -- what the page asks
    def status(self) -> dict:
        """No addresses here: only how many senders are allowed and what arrived."""
        return {"enabled": True, "port": self.port, "allowed_senders": len(self.allow), **self.counts,
                "held": len(self.events), "max_events": self.s["max_events"], "last": self.last, "started": self.started}

    def snapshot(self) -> pl.DataFrame:
        rows = list(self.events)
        df = pl.DataFrame(rows, schema=SCHEMA, orient="row")
        return df.with_columns(pl.lit(None, t).alias(c) for c, t in EXTRA.items())
