"""Append experiment metrics to CSV files with a stable, expanding header."""
import csv
import os
from datetime import datetime
from pathlib import Path


def log_rows(csv_path: str | Path, rows: list[dict], **extra) -> None:
    """Append a batch atomically. New columns leave empty cells in earlier rows."""
    if not rows:
        return
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    batch = [{"timestamp": stamp, "run": row.get("run", extra.get("run")), **extra, **row} for row in rows]
    old_rows, columns = [], []
    if csv_path.exists():
        with csv_path.open(newline="") as f:
            reader = csv.DictReader(f)
            old_rows, columns = list(reader), list(reader.fieldnames or [])
    for row in batch:
        columns.extend(key for key in row if key not in columns)
    tmp = csv_path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(old_rows)
        writer.writerows(batch)
    os.replace(tmp, csv_path)


def log_metrics(csv_path: str | Path, run_name: str, metrics: dict, **extra) -> None:
    """Append a single experiment result."""
    log_rows(csv_path, [{"run": run_name, **extra, **metrics}])
