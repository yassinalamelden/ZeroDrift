"""Issue #15 part 2: the log viewer behind the /logs page.

A user uploads network logs; this module reads them into one table of events, keeps it in memory for a short
time, and answers the page's questions: which devices are there, what happened when, and what looks wrong.

Formats (one upload can mix them, e.g. conn.log + dns.log + files.log):
  Zeek TSV      the default Zeek format: #separator, #path and #fields header lines, then tab-separated rows
  Zeek JSON     one JSON object per line (Zeek's json-logs policy), with ts, uid, id.orig_h, ...
  Wireshark CSV one 802.11 frame per row with Wireshark field names (the WPA3 Attacks Dataset's format);
                the column names are in config (wifi.viewer.csv)

Part 3 (file verdicts): when the server gives the store a lookup (WebDetector.verdict), every SHA-256 in a
files.log is looked up in the EMBER2024 test and challenge sets. A file the model flags becomes an alert on its
event, so its device sorts to the top and its timeline slot is marked; /api/logs/{id}/files lists every file with
its verdict, or "unknown" when the hash is not in those sets. Nothing is downloaded: only the hash is compared.

Wi-Fi scores: when the server has the trained Wi-Fi model (app/web/wifi_model.py), a Wireshark CSV with the WPA3
Attacks Dataset's columns is scored frame by frame. Frames over the model's threshold get the alert "Wi-Fi model:
<attack>", and a card compares the flags with the dataset's labels when the file has them.

Privacy: every MAC and IP address is replaced by a keyed hash (HMAC-SHA256 with a secret salt) as it is read,
shown as dev-1a2b3c4d. Raw addresses are never stored or returned. The salt comes from the environment variable in
wifi.viewer.salt_env when it is set (device names then stay the same across restarts); otherwise the server makes a
random one when it starts, which is never shown or saved. Uploaded files are deleted as soon as they are read; the events live in memory
only, until DELETE, the idle time-out or a server stop.

Safety: logs are read as text. Binary files (program files, PCAP captures) are refused; nothing is run.
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import polars as pl

EXTRA = {"score": pl.Float64, "predicted": pl.String, "label": pl.String}  # Wi-Fi model score, its attack, dataset label
SCHEMA = {"ts": pl.Float64, "device": pl.String, "peer": pl.String, "protocol": pl.String, "event_type": pl.String,
          "detail": pl.String, "log": pl.String, "uid": pl.String, "sha256": pl.String, "bytes": pl.Int64,
          "alert": pl.String}
HEAD_BYTES = 64 * 1024  # read this much to tell the format
DISCONNECT = {"deauthentication", "disassociation"}
FLAGGED_FILE = "flagged by ZeroDrift"
MODEL_ALERT = "Wi-Fi model: "         # + the predicted attack
ALL_FRAMES = "all frames"             # the one "device" of a Wi-Fi CSV without address fields  # the alert on a files.log event whose hash the model flags
MAX_FILES = 500                        # file rows returned by LogStore.files

# 802.11 frame type/subtype (Wireshark's wlan.fc.type_subtype)
SUBTYPES = {0x00: "association request", 0x01: "association response", 0x02: "reassociation request",
            0x03: "reassociation response", 0x04: "probe request", 0x05: "probe response", 0x08: "beacon",
            0x09: "ATIM", 0x0A: "disassociation", 0x0B: "authentication", 0x0C: "deauthentication", 0x0D: "action",
            0x18: "block ack request", 0x19: "block ack", 0x1A: "PS-poll", 0x1B: "RTS", 0x1C: "CTS", 0x1D: "ACK",
            0x20: "data", 0x24: "null data", 0x28: "QoS data", 0x2C: "QoS null"}

MAC = re.compile(r"(?<![0-9a-f])(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}(?![0-9a-f])", re.I)
IPV6 = re.compile(r"(?<![\w:.])(?:[0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}(?![\w:])", re.I)
IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")


class LogError(ValueError):
    """Something wrong with the upload or the request that the user can fix (HTTP 400)."""


class UnknownUpload(KeyError):
    """No upload with this id: never made, deleted or expired (HTTP 404)."""


class Hasher:
    """Keyed hashes for addresses, so the same device keeps one name without its address being kept."""

    def __init__(self, salt: str):
        self.key = salt.encode()
        self.cache: dict[str, str] = {}

    def __call__(self, value) -> str | None:
        value = text(value)
        if not value:
            return None
        value = value.strip().lower().replace("-", ":") if MAC.fullmatch(value.strip()) else value.strip().lower()
        if value not in self.cache:
            self.cache[value] = "dev-" + hmac.new(self.key, value.encode(), hashlib.sha256).hexdigest()[:8]
        return self.cache[value]

    def scrub(self, s: str | None) -> str | None:
        """Replace every MAC, IPv6 and IPv4 address in free text with its hash."""
        if not s:
            return s
        for pattern in (MAC, IPV6, IPV4):
            s = pattern.sub(lambda m: self(m.group()) if m.group().strip(":") else m.group(), s)
        return s


def text(v) -> str | None:
    """A Zeek value as text: unset and empty fields become None, lists are joined."""
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        parts = [t for t in (text(x) for x in v) if t]
        return ",".join(parts) or None
    s = str(v)
    return None if s in ("", "-", "(empty)") else s


def number(v, kind=float):
    try:
        return kind(float(text(v)))
    except (TypeError, ValueError):
        return None


def to_ts(v) -> float | None:
    """Zeek time: epoch seconds, or ISO 8601 when Zeek is set to write it."""
    t = number(v)
    if t is not None:
        return t
    s = text(v)
    if s:
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------- Zeek rows -> events

def zeek_event(path: str, r: dict, h: Hasher, v: dict) -> tuple:
    """One Zeek record as (ts, device, peer, protocol, event_type, detail, log, uid, sha256, bytes, alert)."""
    ts, uid = to_ts(r.get("ts")), text(r.get("uid"))
    orig, resp = r.get("id.orig_h"), r.get("id.resp_h")
    if path == "conn":
        state, proto, service = text(r.get("conn_state")), text(r.get("proto")) or "", text(r.get("service"))
        size = (number(r.get("orig_bytes"), int) or 0) + (number(r.get("resp_bytes"), int) or 0)
        dur = number(r.get("duration"))
        bits = [proto, f"port {text(r.get('id.resp_p')) or '?'}", service, f"state {state}" if state else None,
                f"{dur:.2f} s" if dur is not None else None, f"{size:,} B"]
        alert = "failed connection" if state in v["failed_conn_states"] else None
        return ts, h(orig), h(resp), service or proto or "conn", "connection", " · ".join(b for b in bits if b), \
            "conn", uid, None, size, alert
    if path == "dns":
        rcode, query = text(r.get("rcode_name")), text(r.get("query"))
        bits = [text(r.get("qtype_name")), query, f"→ {rcode}" if rcode else None, h.scrub(text(r.get("answers")))]
        alert = "DNS failure" if rcode in v["dns_fail_rcodes"] else None
        return ts, h(orig), h(resp), "dns", "dns query", " ".join(b for b in bits if b), "dns", uid, None, None, alert
    if path == "files":
        # Zeek 5+ writes uid and id.*; older versions write conn_uids, tx_hosts (sender) and rx_hosts (receiver)
        device = orig or r.get("rx_hosts")
        peer = resp or r.get("tx_hosts")
        uid = uid or (text(r.get("conn_uids")) or "").split(",")[0] or None
        size = number(r.get("seen_bytes"), int) or number(r.get("total_bytes"), int)
        bits = [text(r.get("source")), text(r.get("mime_type")), text(r.get("filename")),
                f"{size:,} B" if size is not None else None]
        sha = (text(r.get("sha256")) or "").lower() or None
        return ts, h(device), h(peer), (text(r.get("source")) or "files").lower(), "file", \
            h.scrub(" · ".join(b for b in bits if b)), "files", uid, sha, size, None
    # any other Zeek log (http, ssl, weird, ...): keep its first few fields as the detail
    skip = {"ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "_path", "_write_ts"}
    bits = [f"{k}={text(x)}" for k, x in r.items() if k not in skip and text(x)][:5]
    return ts, h(orig), h(resp), path, path, h.scrub(" ".join(bits)), path, uid, None, None, None


def read_zeek_tsv(lines, name: str):
    """Yield (path, record) from a Zeek TSV log; returns the number of malformed lines skipped."""
    sep, fields, path, unset, empty = "\t", None, None, "-", "(empty)"
    skipped = 0
    for raw in lines:
        line = raw.rstrip("\r\n")
        if line.startswith("#separator"):
            sep = line.split(" ", 1)[1].encode().decode("unicode_escape")
            continue
        if line.startswith("#"):
            key, _, value = line[1:].partition(sep)
            if key == "fields":
                fields = value.split(sep)
            elif key == "path":
                path = value
            elif key == "unset_field":
                unset = value
            elif key == "empty_field":
                empty = value
            continue
        if not line:
            continue
        if fields is None:
            raise LogError(f"{name}: a Zeek log needs a #fields line before its rows")
        values = line.split(sep)
        if len(values) != len(fields):
            skipped += 1
            continue
        yield path or Path(name).name.split(".")[0], {f: (None if x in (unset, empty) else x) for f, x in zip(fields, values)}
    if skipped:
        yield None, skipped


def read_zeek_json(lines, name: str):
    skipped = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if not isinstance(r, dict):
            skipped += 1
            continue
        path = r.get("_path") or guess_path(r) or Path(name).name.split(".")[0]
        yield path, r
    if skipped:
        yield None, skipped


def guess_path(r: dict) -> str | None:
    if "conn_state" in r:
        return "conn"
    if "query" in r and ("rcode_name" in r or "qtype_name" in r):
        return "dns"
    if "fuid" in r:
        return "files"
    return None


# ---------------------------------------------------------------- Wireshark CSV -> events

def subtype_name(v) -> str:
    s = text(v)
    if s is None:
        return "frame"
    s = s.split(",")[0].strip()
    try:
        code = int(s, 16) if s.lower().startswith("0x") else int(s)
    except ValueError:
        return s.lower()  # already a name
    return SUBTYPES.get(code, f"type 0x{code:02x}")


def pick(header: list[str], names: list[str]) -> str | None:
    return next((n for n in names if n in header), None)


def read_wireshark_csv(path: Path, name: str, header: list[str], h: Hasher, v: dict,
                       scorer=None) -> tuple[pl.DataFrame, list[str]]:
    c = {k: pick(header, names) for k, names in v["csv"].items()}
    cols = [x for x in c.values() if x]
    df = pl.read_csv(path, columns=cols, infer_schema=False)
    ts = df[c["time"]].cast(pl.Float64, strict=False)
    if ts.null_count() == len(ts):
        raise LogError(f"The time column {c['time']} has no numbers; export it as epoch or relative seconds")
    get = lambda key: df[c[key]].to_list() if c[key] else [None] * df.height  # noqa: E731
    events = [subtype_name(x) for x in get("subtype")]
    labels, sizes = get("label"), get("length")
    details = [" · ".join(b for b in (e, f"{number(n, int)} B" if number(n, int) is not None else None,
                                      f"dataset label {text(lab)}" if text(lab) else None) if b)
               for e, n, lab in zip(events, sizes, labels)]
    df = pl.DataFrame({
        "ts": ts, "device": [h(x) for x in get("source")] if c["source"] else [ALL_FRAMES] * df.height,
        "peer": [h(x) for x in get("destination")],
        "protocol": ["802.11"] * df.height, "event_type": events, "detail": [h.scrub(d) for d in details],
        "log": ["wifi"] * df.height, "uid": [None] * df.height, "sha256": [None] * df.height,
        "bytes": [number(n, int) for n in sizes], "alert": [None] * df.height,
    }, schema=SCHEMA).with_columns(pl.Series("label", [text(x) for x in labels], pl.String))
    df, warnings = score_frames(df, path, name, header, scorer, v)
    if not c["source"]:
        warnings.insert(0, f"{name} has no 802.11 address fields ({', '.join(v['csv']['source'])}), so its frames "
                           f"cannot be told apart by device: they share one lane, '{ALL_FRAMES}', and disconnect bursts "
                           "are counted over all frames. (The WPA3 Attacks Dataset's CSVs have no addresses.)")
    return df, warnings


def score_frames(df: pl.DataFrame, path: Path, name: str, header: list[str], scorer,
                 v: dict) -> tuple[pl.DataFrame, list[str]]:
    """Add the Wi-Fi model's score and predicted attack to every frame, if the CSV has the model's columns.
    Warnings name the file as uploaded (name), not the temporary copy that is read (path)."""
    if scorer is None:
        return df, []
    share = scorer.coverage(header)
    if share < v["model_min_columns"]:
        need = scorer.columns()
        return df, [f"{name}: only {sum(c in header for c in need)} of the {len(need)} columns the Wi-Fi model reads "
                    "are in this CSV, so its frames are not scored. Export all the fields of the WPA3 Attacks Dataset "
                    "(see report/wifi.md)."]
    cols = [c for c in scorer.columns() if c in header]
    frames = pl.read_csv(path, columns=cols, infer_schema=False)  # text, as in training (data/wifi.py)
    score, predicted = scorer.score(frames)
    df = df.with_columns(pl.Series("score", score, pl.Float64), pl.Series("predicted", predicted, pl.String))
    warn = [] if share == 1 else [f"{name}: {len(cols)} of {len(scorer.columns())} model columns found; the "
                                  "missing ones are read as empty, so scores may be less reliable."]
    return df, warn


def mark_bursts(df: pl.DataFrame, window: float, threshold: int) -> pl.DataFrame:
    """nzyme-style disconnection monitor: deauth + disassoc frames per device per window, at or over a threshold."""
    win = (pl.col("ts") / window).floor()
    hits = (df.filter(pl.col("event_type").is_in(list(DISCONNECT)) & pl.col("device").is_not_null())
              .group_by("device", win.alias("w")).agg(pl.len().alias("n")).filter(pl.col("n") >= threshold))
    if hits.is_empty():
        return df
    flagged = df.with_columns(win.alias("w")).join(hits, on=["device", "w"], how="left")
    burst = pl.col("n").is_not_null() & pl.col("event_type").is_in(list(DISCONNECT))
    return flagged.with_columns(pl.when(burst).then(pl.lit("disconnect burst")).otherwise(pl.col("alert")).alias("alert")) \
                  .drop("w", "n")


# ---------------------------------------------------------------- reading one file

def sniff(path: Path, name: str, v: dict) -> tuple[str, list[str] | None]:
    """Tell the format from the first bytes; refuse binaries."""
    with open(path, "rb") as f:
        head = f.read(HEAD_BYTES)
    if not head.strip():
        raise LogError(f"{name} is empty")
    if head.startswith(b"MZ") or b"\x00" in head:
        raise LogError(f"{name} is a binary file. The viewer reads text logs only and never accepts program files or "
                       "captures; turn a PCAP into Zeek logs or a Wireshark CSV first.")
    first = head.decode("utf-8", "replace").lstrip("\ufeff").lstrip()
    if first.startswith("#separator"):
        return "zeek-tsv", None
    if first.startswith("{"):
        return "zeek-json", None
    header = next(csv.reader(io.StringIO(first.splitlines()[0])), [])
    header = [x.strip() for x in header]
    if pick(header, v["csv"]["time"]) and (pick(header, v["csv"]["source"]) or pick(header, v["csv"]["subtype"])):
        return "wireshark-csv", header
    need = f"one of {v['csv']['time']} and one of {v['csv']['source'] + v['csv']['subtype']}"
    raise LogError(f"{name}: unsupported format. Upload Zeek logs (TSV or JSON lines) or a Wireshark CSV with {need}.")


def read_file(path: Path, name: str, h: Hasher, v: dict, scorer=None) -> tuple[str, pl.DataFrame, list[str]]:
    fmt, header = sniff(path, name, v)
    warnings = []
    if fmt == "wireshark-csv":
        df, warnings = read_wireshark_csv(path, name, header, h, v, scorer)
    else:
        reader = read_zeek_tsv if fmt == "zeek-tsv" else read_zeek_json
        cols = {k: [] for k in SCHEMA}
        with open(path, encoding="utf-8", errors="replace") as f:
            for log, r in reader(f, name):
                if log is None:
                    warnings.append(f"{name}: {r:,} malformed lines skipped")
                    continue
                for k, x in zip(SCHEMA, zeek_event(log, r, h, v)):
                    cols[k].append(x)
        df = pl.DataFrame(cols, schema=SCHEMA)
        files = df.filter(pl.col("log") == "files")
        if files.height and files["sha256"].null_count() == files.height:
            warnings.append(f"{name}: files.log has no sha256 values, so its files cannot be matched to ZeroDrift "
                            "verdicts. Zeek writes SHA-256 only when a script asks for it: add "
                            "`@load frameworks/files/hash-all-files` to local.zeek (check your Zeek version's docs).")
    df = df.with_columns(pl.lit(None, t).alias(c) for c, t in EXTRA.items() if c not in df.columns)
    df = df.select(*SCHEMA, *EXTRA)
    missing = df["ts"].null_count()
    if missing:
        warnings.append(f"{name}: {missing:,} events without a time were dropped")
        df = df.filter(pl.col("ts").is_not_null())
    if df.is_empty():
        raise LogError(f"{name} has no events")
    return fmt, df, warnings


# ---------------------------------------------------------------- the store

@dataclass
class Upload:
    events: pl.DataFrame
    formats: list[str]
    names: list[str]
    warnings: list[str]
    used: float
    sample: bool = False
    meta: dict = field(default_factory=dict)


class LogStore:
    """Uploads held in memory under random ids, forgotten after the idle time-out, on DELETE, or when full."""

    def __init__(self, cfg: dict, root: Path | None = None, lookup: Callable[[str], dict | None] | None = None,
                 scorer=None):
        self.v = cfg["wifi"]["viewer"]
        self.normal = set(cfg["wifi"]["data"]["normal"])
        self.scorer = scorer  # app.web.wifi_model.WifiScorer, or None
        self.root = root
        self.lookup = lookup  # SHA-256 -> ZeroDrift verdict, or None when the file is not in the dataset
        self.max_bytes = int(self.v["max_upload_mb"] * 1024 * 1024)
        self.items: dict[str, Upload] = {}
        self.lock = threading.Lock()
        self.now = time.monotonic
        salt = os.environ.get(self.v["salt_env"], "")
        self.salt_from_env = len(salt) >= 8
        self.salt = salt if self.salt_from_env else secrets.token_hex(32)  # random for this server run

    def hasher(self) -> Hasher:
        return Hasher(self.salt)

    # -- uploads

    def add(self, files: list[tuple[str, Path]], sample: bool = False) -> dict:
        """Read the saved files (name, path) into one upload. The caller deletes the files afterwards."""
        h = self.hasher()
        if not files:
            raise LogError("Choose at least one log file")
        frames, formats, warnings = [], [], []
        for name, path in files:
            fmt, df, warn = read_file(path, name, h, self.v, self.scorer)
            frames.append(df)
            formats.append(fmt)
            warnings += warn
        return self.keep(pl.concat(frames), sorted(set(formats)), [n for n, _ in files], warnings, sample)

    def add_live(self, feed) -> dict:
        """The router feed's messages so far (app/web/router.py) as one upload, so every view works on them."""
        events = feed.snapshot()
        if events.is_empty():
            raise LogError("No router messages yet. Check that the router's remote log server points to this computer "
                           f"(UDP port {feed.port}) and that --router-ip is the address the router sends from.")
        warn = ["Live router feed: times are when this server received each message. The event types come from the "
                "rules in wifi.router.rules; check them against your router's messages (each event's detail). MAC and IP "
                "addresses are hashed; other names in the messages, such as the Wi-Fi network's name or device host "
                "names, are shown as the router sent them."]
        if len(feed.events) == feed.events.maxlen:
            warn.append(f"Only the last {feed.events.maxlen:,} messages are kept.")
        return self.keep(events, ["router-syslog"], ["live router feed"], warn, live=True)

    def keep(self, events: pl.DataFrame, formats: list[str], names: list[str], warnings: list[str],
             sample: bool = False, live: bool = False) -> dict:
        """Alerts, ids and the store, shared by uploads, samples and the live feed."""
        events = events.sort("ts", maintain_order=True)
        verdicts = self.verdicts(events)
        flagged = [sha for sha, v in verdicts.items() if v and v["flagged"]]
        if flagged:
            events = events.with_columns(pl.when(pl.col("sha256").is_in(flagged)).then(pl.lit(FLAGGED_FILE))
                                         .otherwise(pl.col("alert")).alias("alert"))
        events = mark_bursts(events, self.v["burst_window_s"], self.v["burst_threshold"])
        if self.scorer is not None:  # frames over the model's threshold, unless a rule already marked them
            hit = (pl.col("score") > self.scorer.threshold) & pl.col("alert").is_null()
            events = events.with_columns(pl.when(hit).then(pl.lit(MODEL_ALERT) + pl.col("predicted"))
                                         .otherwise(pl.col("alert")).alias("alert"))
        events = events.with_row_index("id")
        upload = Upload(events, formats, names, warnings, self.now(), sample, {"verdicts": verdicts, "live": live})
        uid = secrets.token_urlsafe(12)
        with self.lock:
            self.purge()
            while len(self.items) >= self.v["max_sessions"]:
                del self.items[min(self.items, key=lambda k: self.items[k].used)]
            self.items[uid] = upload
        return {"id": uid, **self.overview(upload)}

    def verdicts(self, events: pl.DataFrame) -> dict[str, dict | None]:
        """Each distinct SHA-256 of the upload's files.log, with the model's verdict (None = not in the dataset)."""
        if self.lookup is None:
            return {}
        hashes = events.filter(pl.col("sha256").is_not_null())["sha256"].unique().sort().to_list()
        return {sha: self.lookup(sha) for sha in hashes}

    def purge(self) -> None:
        limit = self.now() - 60 * self.v["ttl_minutes"]
        for k in [k for k, u in self.items.items() if u.used < limit]:
            del self.items[k]

    def get(self, uid: str) -> Upload:
        with self.lock:
            self.purge()
            if uid not in self.items:
                raise UnknownUpload("This upload is not here any more (deleted, expired after "
                                    f"{self.v['ttl_minutes']} idle minutes, or the server restarted). Upload it again.")
            self.items[uid].used = self.now()
            return self.items[uid]

    def delete(self, uid: str) -> None:
        with self.lock:
            if self.items.pop(uid, None) is None:
                raise UnknownUpload("No such upload")

    def samples(self) -> list[dict]:
        folder = self.sample_dir()
        if folder is None:
            return []
        out = []
        for d in sorted(p for p in folder.iterdir() if p.is_dir()):
            files = sorted(p for p in d.iterdir() if p.is_file() and p.name.lower() != "readme.txt")
            if files:
                note = d / "README.txt"
                out.append({"name": d.name, "files": [p.name for p in files],
                            "note": note.read_text(encoding="utf-8").strip() if note.exists() else ""})
        return out

    def sample_dir(self) -> Path | None:
        folder = Path(self.v["sample_dir"])
        if not folder.is_absolute() and self.root is not None:
            folder = self.root / folder
        return folder if folder.is_dir() else None

    def add_sample(self, name: str) -> dict:
        found = next((s for s in self.samples() if s["name"] == name), None)
        if found is None:
            raise UnknownUpload(f"No sample called {name!r}. Make the samples with: python scripts/make_sample_logs.py")
        d = self.sample_dir() / found["name"]
        return self.add([(f, d / f) for f in found["files"]], sample=True)

    # -- questions the page asks

    def overview(self, u: Upload) -> dict:
        e = u.events
        return {"formats": u.formats, "files": u.names, "events": e.height, "devices": e["device"].n_unique(),
                "live": u.meta.get("live", False),
                "start": e["ts"].min(), "end": e["ts"].max(), "warnings": u.warnings, "sample": u.sample,
                "logs": dict(e.group_by("log").agg(pl.len()).sort("log").iter_rows()),
                "protocols": sorted(x for x in e["protocol"].unique().to_list() if x),
                "event_types": sorted(x for x in e["event_type"].unique().to_list() if x),
                "counts": {c: {k: n for k, n in e.group_by(c).agg(pl.len()).iter_rows() if k}
                           for c in ("protocol", "event_type")},
                "model_threshold": self.scorer.threshold if self.scorer is not None else None}

    def events(self, uid: str, device: str | None = None, protocol: str | None = None, event_type: str | None = None,
               log: str | None = None, uid_filter: str | None = None, alert: bool = False, q: str | None = None,
               start: float | None = None, end: float | None = None, offset: int = 0, limit: int = 100) -> dict:
        if not 1 <= limit <= self.v["page_size_max"]:
            raise LogError(f"limit must be between 1 and {self.v['page_size_max']}")
        if offset < 0:
            raise LogError("offset must be 0 or more")
        e = self.get(uid).events
        conds = []
        if device:
            conds.append((pl.col("device") == device) | (pl.col("peer") == device))
        for col, value in (("protocol", protocol), ("event_type", event_type), ("log", log), ("uid", uid_filter)):
            if value:
                conds.append(pl.col(col) == value)
        if alert:
            conds.append(pl.col("alert").is_not_null())
        if q:
            conds.append(pl.col("detail").str.to_lowercase().str.contains(q.lower()[:80], literal=True))
        if start is not None:
            conds.append(pl.col("ts") >= start)
        if end is not None:
            conds.append(pl.col("ts") <= end)
        if conds:
            e = e.filter(pl.all_horizontal(conds))
        return {"total": e.height, "offset": offset, "limit": limit, "rows": e.slice(offset, limit).to_dicts()}

    def files(self, uid: str) -> dict:
        """Every file of the upload's files.log, with ZeroDrift's verdict when its hash is in the dataset."""
        u = self.get(uid)
        rows = u.events.filter(pl.col("log") == "files").select("id", "ts", "device", "peer", "uid", "detail", "sha256")
        verdicts = u.meta.get("verdicts", {})
        out, counts = [], {"flagged": 0, "not flagged": 0, "unknown": 0, "no hash": 0}
        for r in rows.iter_rows(named=True):
            v = verdicts.get(r["sha256"]) if r["sha256"] else None
            status = "no hash" if not r["sha256"] else "unknown" if v is None else "flagged" if v["flagged"] else "not flagged"
            counts[status] += 1
            if len(out) < MAX_FILES:
                out.append({**r, "status": status, "verdict": v})
        return {"available": self.lookup is not None, "total": rows.height, "counts": counts, "files": out}

    def timeline(self, uid: str, buckets: int | None = None) -> dict:
        n = buckets or self.v["timeline_buckets"]
        if not 4 <= n <= 400:
            raise LogError("buckets must be between 4 and 400")
        e = self.get(uid).events.filter(pl.col("device").is_not_null())
        if e.is_empty():
            return {"start": None, "end": None, "bucket_s": None, "lanes": []}
        t0, t1 = e["ts"].min(), e["ts"].max()
        width = max((t1 - t0) / n, 1e-6)
        ranked = (e.group_by("device").agg(pl.col("alert").is_not_null().sum().alias("a"), pl.len().alias("n"))
                   .sort(["a", "n", "device"], descending=[True, True, False]))
        top = ranked["device"].head(self.v["timeline_lanes"]).to_list()
        lane = pl.when(pl.col("device").is_in(top)).then(pl.col("device")).otherwise(pl.lit("other devices"))
        b = ((pl.col("ts") - t0) / width).floor().cast(pl.Int64).clip(0, n - 1)
        agg = e.group_by(lane.alias("lane"), b.alias("b")).agg(pl.len().alias("n"), pl.col("alert").is_not_null().sum().alias("a"))
        lanes = []
        for name in top + (["other devices"] if len(ranked) > len(top) else []):
            part = agg.filter(pl.col("lane") == name)
            counts, alerts = [0] * n, [0] * n
            for _, i, c, a in part.iter_rows():
                counts[i], alerts[i] = int(c), int(a)
            lanes.append({"device": name, "counts": counts, "alerts": alerts})
        return {"start": t0, "end": t1, "bucket_s": width, "lanes": lanes}

    def model_card(self, e: pl.DataFrame, has_wifi: bool) -> dict:
        card = {"key": "model", "title": "Wi-Fi attack model", "value": 0, "unit": "frames flagged", "applies": False,
                "rows": []}
        scored = e.filter(pl.col("score").is_not_null())
        if not has_wifi:
            return {**card, "note": "Needs a Wireshark CSV of 802.11 frames."}
        if self.scorer is None:
            return {**card, "note": "No Wi-Fi model on this server (train it: python -m train.train_wifi)."}
        if scored.is_empty():
            return {**card, "note": "This CSV does not have the model's columns; see the warning above."}
        thr = self.scorer.threshold
        flagged = scored.filter(pl.col("score") > thr)
        kinds = flagged.group_by("predicted").agg(pl.len().alias("n")).sort(["n", "predicted"], descending=[True, False])
        note = (f"Residual MLP trained on the WPA3 Attacks Dataset. A frame is flagged when 1 - P(normal) is over {thr:.3f}, "
                f"the threshold for 1% false alarms on its validation frames. {flagged.height:,} of {scored.height:,} "
                "frames flagged")
        if kinds.height:
            note += ": " + ", ".join(f"{k} {n:,}" for k, n in kinds.head(4).iter_rows())
        note += "."
        labelled = scored.filter(pl.col("label").is_not_null())
        if labelled.height:
            attack = labelled.filter(~pl.col("label").is_in(list(self.normal)))
            normal = labelled.filter(pl.col("label").is_in(list(self.normal)))
            rate = lambda d: f"{(d['score'] > thr).mean():.1%}" if d.height else "none in this file"  # noqa: E731
            note += (f" Against this file's dataset labels: attack frames flagged {rate(attack)}, "
                     f"normal frames flagged {rate(normal)}.")
        note += " Trained on one lab network: on other networks its scores are untested."
        rows = (flagged.filter(pl.col("device").is_not_null()).group_by("device").agg(pl.len().alias("count"))
                .sort(["count", "device"], descending=[True, False]).head(5).to_dicts())
        return {**card, "value": flagged.height, "applies": True, "rows": rows, "note": note}

    def summary(self, uid: str) -> dict:
        u = self.get(uid)
        e = u.events
        has = lambda log: (e["log"] == log).any()  # noqa: E731

        def top(frame: pl.DataFrame, k: int = 5) -> list[dict]:
            return (frame.filter(pl.col("device").is_not_null()).group_by("device").agg(pl.len().alias("count"))
                    .sort(["count", "device"], descending=[True, False]).head(k).to_dicts())

        talkers = (e.filter(pl.col("device").is_not_null()).group_by("device")
                    .agg(pl.len().alias("events"), pl.col("bytes").sum().alias("bytes"))
                    .sort(["events", "device"], descending=[True, False]).head(5).to_dicts())
        failed = e.filter(pl.col("alert") == "failed connection")
        dns = e.filter(pl.col("alert") == "DNS failure")
        burst_rows = e.filter(pl.col("alert") == "disconnect burst")
        file_rows = e.filter(pl.col("log") == "files")
        flagged_files = e.filter(pl.col("alert") == FLAGGED_FILE)
        hashed = file_rows.filter(pl.col("sha256").is_not_null())
        known = sum(1 for sha in hashed["sha256"].to_list() if u.meta.get("verdicts", {}).get(sha) is not None)
        if not file_rows.height:
            files_note = "Needs a Zeek files.log with SHA-256 hashes."
        elif self.lookup is None:
            files_note = "This server has no model loaded, so files cannot be checked."
        elif not hashed.height:
            files_note = "The files.log has no SHA-256 values; see the warning above."
        else:
            files_note = (f"{known:,} of {hashed.height:,} files are in the EMBER2024 test or challenge set and have a "
                          "verdict; the others are unknown. Only the hash is compared, no file is downloaded.")
        w = self.v["burst_window_s"]
        bursts = (burst_rows.group_by("device", (pl.col("ts") / w).floor().alias("w"))
                  .agg(pl.col("ts").min().alias("start"), pl.len().alias("count"))
                  .sort(["count", "start"], descending=[True, False]))
        cards = [
            {"key": "talkers", "title": "Top talkers", "value": e["device"].n_unique(), "unit": "devices",
             "applies": True, "rows": talkers, "note": "Events and bytes per device."},
            {"key": "failed", "title": "Failed connections", "value": failed.height, "unit": "connections",
             "applies": bool(has("conn")), "rows": top(failed),
             "note": f"Zeek conn_state in {', '.join(self.v['failed_conn_states'])}." if has("conn")
             else "Needs a Zeek conn.log."},
            {"key": "dns", "title": "DNS failures", "value": dns.height, "unit": "queries",
             "applies": bool(has("dns")), "rows": top(dns),
             "note": f"Answer code {', '.join(self.v['dns_fail_rcodes'])}." if has("dns") else "Needs a Zeek dns.log."},
            {"key": "bursts", "title": "Disconnect bursts", "value": bursts.height, "unit": "bursts",
             "applies": bool(has("wifi")), "rows": bursts.head(5).select("device", "start", "count").to_dicts(),
             "note": (f"Deauthentication + disassociation frames from one device, {self.v['burst_threshold']} or more "
                      f"in {w} s" + (" (this CSV has no addresses, so all frames count as one)."
                                     if (e.filter(pl.col("log") == "wifi")["device"] == ALL_FRAMES).all() else ".")
                      if has("wifi") else "Needs 802.11 frames (a Wireshark CSV); Zeek logs have none.")},
            {"key": "files", "title": "File verdicts", "value": flagged_files.height, "unit": "flagged files",
             "applies": bool(file_rows.height) and self.lookup is not None and bool(hashed.height), "rows": top(flagged_files),
             "note": files_note},
        ]
        cards.append(self.model_card(e, has("wifi")))
        router = e.filter(pl.col("log") == "router")
        kinds = router.group_by("event_type").agg(pl.len().alias("n")).sort(["n", "event_type"], descending=[True, False])
        cards.append({"key": "router", "title": "Router events", "value": int(router["alert"].is_not_null().sum()),
                      "unit": "alerts", "applies": bool(router.height),
                      "rows": top(router.filter(pl.col("event_type") == "wifi disconnect")),
                      "note": ("By type: " + ", ".join(f"{k} {n:,}" for k, n in kinds.head(6).iter_rows())
                               + ". Rows: devices with the most Wi-Fi disconnects.") if router.height
                      else "Needs the live router feed (python -m app.web.server --syslog --router-ip <router>)."})
        dev = pl.concat([e.select(pl.col("device").alias("d"), "ts", "bytes", "alert", "protocol"),
                         e.select(pl.col("peer").alias("d"), "ts", pl.lit(None, pl.Int64).alias("bytes"),
                                  pl.lit(None, pl.String).alias("alert"), "protocol")]).filter(pl.col("d").is_not_null())
        devices = (dev.group_by("d").agg(pl.len().alias("events"), pl.col("bytes").sum().alias("bytes"),
                                         pl.col("alert").is_not_null().sum().alias("alerts"),
                                         pl.col("ts").min().alias("first"), pl.col("ts").max().alias("last"),
                                         pl.col("protocol").unique().sort().head(4).alias("protocols"))
                   .rename({"d": "device"}).sort(["alerts", "events", "device"], descending=[True, True, False]))
        return {**self.overview(u), "cards": cards, "device_list": devices.head(200).to_dicts(),
                "device_total": devices.height}
