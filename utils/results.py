"""Every experiment appends one row of metrics to a CSV, so report tables build automatically."""
import csv
import os
from datetime import datetime
from pathlib import Path


def log_metrics(csv_path: str | Path, run_name: str, metrics: dict, **extra) -> None:
    """Append one row. If it brings new columns, older rows get empty cells for them."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "run": run_name, **extra, **metrics}
    rows, columns = [], []
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            rows, columns = list(reader), list(reader.fieldnames or [])
    columns += [c for c in row if c not in columns]
    tmp = csv_path.with_suffix(".tmp")  # replace at the end, so a crash cannot lose old results
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows([*rows, row])
    os.replace(tmp, csv_path)
