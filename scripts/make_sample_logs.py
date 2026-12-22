"""Issue #15: sample logs for the /logs page's "Load sample" button, written to wifi.viewer.sample_dir (git-ignored).

    python scripts/make_sample_logs.py                    # the constructed Zeek sample, plus a WPA3 slice if downloaded
    python scripts/make_sample_logs.py --capture deauth   # which WPA3 capture to slice (part of its file name)

zeek-constructed/  conn.log, dns.log and files.log in Zeek's TSV format, made up here to show the viewer's
                   features: a port scan (failed connections), lookups of random-looking names (DNS failures),
                   ordinary web traffic and three downloads. It is NOT real traffic: addresses come from the ranges
                   reserved for documentation (RFC 5737). Two downloads carry the SHA-256 of real EMBER2024
                   challenge files, one the model catches and one it misses (picked from the committed
                   website/public/data/explorer.json), so the page can show ZeroDrift's verdicts; their file names
                   are made up and the files themselves are never downloaded. The third hash is of a made-up name,
                   so it shows as unknown.
wpa3-<capture>/    --rows consecutive frames of one real capture of the WPA3 Attacks Dataset (Halbouni, Ong and Leow,
                   Mendeley Data, doi:10.17632/cxx5t5nw7z.3, CC BY 4.0), if it is in data/raw/wpa3/. The window starts
                   at the attack's first frame in the Wi-Fi model's test period (data/wifi.py), so the model never
                   trained on the attack frames it scores in the sample. The normal frames in the same window come
                   from normal traffic's training period (each class is split in time separately).
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.config import REPO_ROOT, load_config  # noqa: E402

FIELDS = {
    "conn": ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "service", "duration",
             "orig_bytes", "resp_bytes", "conn_state"],
    "dns": ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "proto", "query", "qtype_name",
            "rcode_name", "answers"],
    "files": ["ts", "fuid", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p", "source", "mime_type",
              "filename", "seen_bytes", "md5", "sha1", "sha256"],
}
NOTE = ("Constructed sample, not real traffic. Addresses are from the documentation ranges (RFC 5737). It shows the "
        "viewer's cards: a port scan, failed DNS lookups and downloads. {files}")
REAL_NOTE = ("Two downloads carry the SHA-256 of real EMBER2024 challenge files (one ZeroDrift catches, one it misses); "
             "their names are made up and the files are not included. The third hash is of a made-up name: unknown.")
FAKE_NOTE = "The file hashes are hashes of made-up names, so they show as unknown."


def real_hashes(path: Path) -> dict[str, str] | None:
    """One caught and one missed challenge file from the website's explorer.json: {"caught": sha256, "missed": sha256}."""
    if not path.exists():
        return None
    files = json.loads(path.read_text(encoding="utf-8"))["files"]
    out = {}
    for key in sorted(files, key=lambda k: (k.split(":")[0], int(k.split(":")[1]))):
        f = files[key]
        if f["split"] == "challenge" and f["outcome"] in ("caught", "missed") and f["family"]:
            out.setdefault(f["outcome"], f["sha256"])
    return out if len(out) == 2 else None


def write_zeek(path: Path, log: str, rows: list[list]) -> None:
    lines = ["#separator \\x09", "#set_separator\t,", "#empty_field\t(empty)", "#unset_field\t-", f"#path\t{log}",
             "#fields\t" + "\t".join(FIELDS[log])]
    lines += ["\t".join("-" if v is None else str(v) for v in r) for r in rows]
    path.write_text("\n".join(lines + ["#close\t2026-12-01-10-20-00"]) + "\n", encoding="utf-8")


def constructed(out: Path, seed: int, real: dict[str, str] | None = None) -> None:
    rng = random.Random(seed)
    t0 = 1764583200.0  # 2025-12-01 10:00 UTC
    hosts = [f"192.0.2.{i}" for i in (10, 11, 12, 13, 14)]
    servers = [f"198.51.100.{i}" for i in (20, 21, 22, 23)]
    resolver, scanner, target = "192.0.2.1", "203.0.113.66", "192.0.2.12"
    conn, dns, files = [], [], []
    uid = lambda: "C" + "".join(rng.choice("abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(17))  # noqa: E731
    sites = ["updates.example.com", "mail.example.org", "news.example.net", "cdn.example.com", "docs.example.org"]
    for _ in range(260):  # ordinary browsing over 20 minutes
        t = t0 + rng.uniform(0, 1200)
        h, s, site = rng.choice(hosts), rng.choice(servers), rng.choice(sites)
        dns.append([t - 0.05, uid(), h, rng.randint(40000, 60000), resolver, 53, "udp", site, "A", "NOERROR", s])
        conn.append([t, uid(), h, rng.randint(40000, 60000), s, 443, "tcp", "ssl", round(rng.uniform(0.2, 30), 3),
                     rng.randint(400, 9000), rng.randint(2000, 400000), "SF"])
    for i in range(120):  # a scan of one host from outside, seconds 600-660
        t = t0 + 600 + i * 0.5
        conn.append([t, uid(), scanner, rng.randint(40000, 60000), target, 1 + i * 7, "tcp", None, None, 0, 0,
                     rng.choice(["S0", "S0", "REJ"])])
    for i in range(40):  # random-looking names that do not resolve, from one host
        t = t0 + 300 + i * 9
        name = "".join(rng.choice("bcdfghjklmnpqrstvwxz0123456789") for _ in range(14)) + ".example"
        dns.append([t, uid(), hosts[3], rng.randint(40000, 60000), resolver, 53, "udp", name, "A", "NXDOMAIN", None])
    downloads = [("setup_tool.exe", "application/x-dosexec", 482304, hosts[1], (real or {}).get("caught")),
                 ("update_helper.exe", "application/x-dosexec", 215040, hosts[4], (real or {}).get("missed")),
                 ("report.pdf", "application/pdf", 91234, hosts[2], None)]
    for name, mime, size, h, sha in downloads:
        t = t0 + rng.uniform(100, 1100)
        u = uid()
        s = rng.choice(servers)
        conn.append([t, u, h, rng.randint(40000, 60000), s, 80, "tcp", "http", 2.4, 512, size + 600, "SF"])
        digest = lambda algo: hashlib.new(algo, f"constructed sample {name}".encode()).hexdigest()  # noqa: E731
        # a real file's MD5 and SHA-1 are not in the dataset's metadata, so they are left unset
        md5, sha1, sha256 = (None, None, sha) if sha else (digest("md5"), digest("sha1"), digest("sha256"))
        files.append([t + 0.3, "F" + u[1:], u, h, 51000, s, 80, "HTTP", mime, name, size, md5, sha1, sha256])
    out.mkdir(parents=True, exist_ok=True)
    for log, rows in (("conn", conn), ("dns", dns), ("files", files)):
        rows.sort(key=lambda r: r[0])
        write_zeek(out / f"{log}.log", log, [[f"{r[0]:.6f}", *r[1:]] for r in rows])
    (out / "README.txt").write_text(NOTE.format(files=REAL_NOTE if real else FAKE_NOTE) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(conn)} connections, {len(dns)} DNS lookups, {len(files)} files)")


def test_window_start(src: Path, d: dict) -> tuple[int, str] | None:
    """File row where the attack with the most test-period frames enters its test period, and that attack."""
    import polars as pl

    lazy = pl.scan_csv(src, infer_schema=False)
    names = lazy.collect_schema().names()
    label = next((c for c in d["label"] if c in names), None)
    if label is None:
        return None
    df = lazy.select(label).with_row_index("r").collect()
    pos = (pl.col("r").rank("ordinal").over(label) - 1) / pl.len().over(label)
    start = d["split"][0] + d["split"][1] + d["gap"]  # where the test part of each class begins
    test = (df.with_columns(pos.alias("pos")).filter((pl.col("pos") >= start) & ~pl.col(label).is_in(d["normal"]))
              .group_by(label).agg(pl.len().alias("n"), pl.col("r").min().alias("first")).sort("n", descending=True))
    return (int(test["first"][0]), test[label][0]) if test.height else None


def wpa3_slice(raw: Path, out_root: Path, capture: str, rows: int, d: dict) -> None:
    found = sorted(p for p in raw.rglob("*.csv") if capture.lower() in p.name.lower()) if raw.is_dir() else []
    if not found:
        print(f"no WPA3 capture matching {capture!r} in {raw}; download the dataset there for the real Wi-Fi sample")
        return
    src = found[0]
    stem = src.stem.lower().replace(" ", "-")
    out = out_root / f"wpa3-{stem}"
    out.mkdir(parents=True, exist_ok=True)
    found_start = test_window_start(src, d)
    first, attack = found_start if found_start else (0, None)
    n = 0
    with open(src, newline="", encoding="utf-8", errors="replace") as f, \
            open(out / f"{stem}.csv", "w", newline="", encoding="utf-8") as g:
        reader, writer = csv.reader(f), csv.writer(g)
        writer.writerow(next(reader))
        for i, row in enumerate(reader):
            if i >= first + rows:
                break
            if i >= first:
                writer.writerow(row)
                n += 1
    where = (f"starting at frame {first + 1:,}, where the {attack} frames enter the Wi-Fi model's test period: the model "
             f"never trained on the attack frames here (the normal frames in this window are from normal traffic's "
             f"training period)" if attack else "from the start of the capture")
    (out / "README.txt").write_text(
        f"Real capture: {n:,} consecutive frames of {src.name}, {where}. From the WPA3 Attacks Dataset (Halbouni, Ong "
        "and Leow, Mendeley Data, doi:10.17632/cxx5t5nw7z.3, CC BY 4.0).\n", encoding="utf-8")
    print(f"wrote {out} from {src.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample logs for the /logs page")
    parser.add_argument("--capture", default="deauth", help="part of the WPA3 capture's file name")
    parser.add_argument("--rows", type=int, default=20000, help="frames to copy from the WPA3 capture")
    args = parser.parse_args()
    cfg = load_config()
    out = REPO_ROOT / cfg["wifi"]["viewer"]["sample_dir"]
    real = real_hashes(REPO_ROOT / "website" / "public" / "data" / "explorer.json")
    if real is None:
        print("website/public/data/explorer.json not found or without a caught and a missed challenge file: "
              "the sample's file hashes are made up")
    constructed(out / "zeek-constructed", cfg.get("seed", 42), real)
    wpa3_slice(REPO_ROOT / cfg["paths"].get("data_root", "data/raw") / "wpa3", out, args.capture, args.rows, cfg["wifi"]["data"])


if __name__ == "__main__":
    main()
