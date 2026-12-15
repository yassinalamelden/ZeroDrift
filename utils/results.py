"""Every experiment appends one row of metrics to a CSV, so report tables build automatically."""
import csv
from datetime import datetime
from pathlib import Path


def log_metrics(csv_path: str | Path, run_name: str, metrics: dict, **extra) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "run": run_name, **extra, **metrics}
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
