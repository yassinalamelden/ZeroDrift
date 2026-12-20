import io
import zipfile
from collections.abc import Iterator
from math import log2

from scripts.download_data import unique_records, week_of
from utils.config import REPO_ROOT


def raw_records(cfg: dict, weeks: tuple[int, int], sha256: set[str] | None = None) -> Iterator[dict]:
    """Stream the first matching occurrence of each hash in the inclusive window."""
    root = REPO_ROOT / cfg["paths"]["data_root"]
    file_type = cfg["data"]["file_type"]
    first, last = weeks

    def lines():
        for split, low, high in (("train", first, min(last, 52)), ("test", max(first, 53), last)):
            if low > high:
                continue
            with zipfile.ZipFile(root / f"{file_type}_{split}.zip") as archive:
                members = sorted(n for n in archive.namelist() if n.endswith(".jsonl"))
                for member in members:
                    if low <= week_of(member) <= high:
                        with archive.open(member) as stream, io.TextIOWrapper(stream, encoding="utf-8") as reader:
                            yield from reader

    for record in unique_records(lines(), file_type):
        if sha256 is None or record["sha256"] in sha256:
            yield record


def flatten(record: dict) -> dict[str, list[str]]:
    """Project raw PE metadata onto false-positive profile fields."""
    header = record.get("header") or {}
    coff = header.get("coff") or {}
    optional = header.get("optional") or {}
    certs = (record.get("authenticode") or {}).get("num_certs")
    size = (record.get("general") or {}).get("size")
    sections = (record.get("section") or {}).get("sections") or []
    major = optional.get("major_linker_version")
    minor = optional.get("minor_linker_version")
    ratio = record.get("detection_ratio")
    return {
        "import_dll": [dll.lower() for dll in record.get("imports") or {}],
        "section_name": [s["name"] for s in sections if s.get("name")],
        "signed": [] if certs is None else ["yes" if certs > 0 else "no"],
        "machine": [coff["machine"]] if coff.get("machine") else [],
        "subsystem": [optional["subsystem"]] if optional.get("subsystem") else [],
        "linker_version": [f"{major}.{minor}"] if major is not None and minor is not None else [],
        "size_bucket": [f"2^{int(log2(size))}"] if size and size > 0 else [],
        "av_detections": [ratio.split("/", 1)[0]] if ratio else [],
        "file_property": list(record.get("file_property") or []),
        "caps_namespace": [c["Namespace"].split("/", 1)[0] for c in record.get("caps") or [] if c.get("Namespace")],
    }
