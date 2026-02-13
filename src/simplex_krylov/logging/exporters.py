"""Export iteration logs to CSV and JSON."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from simplex_krylov.logging.records import records_to_dicts
from simplex_krylov.types import IterationRecord


def export_csv(records: list[IterationRecord], path: str | Path) -> None:
    """Write iteration records to a CSV file.

    Parameters
    ----------
    records : list[IterationRecord]
        Per-iteration log records.
    path : str or Path
        Output file path.
    """
    if not records:
        return

    rows = records_to_dicts(records)
    fieldnames = list(rows[0].keys())

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def export_json(records: list[IterationRecord], path: str | Path) -> None:
    """Write iteration records to a JSON file.

    Parameters
    ----------
    records : list[IterationRecord]
        Per-iteration log records.
    path : str or Path
        Output file path.
    """
    rows = records_to_dicts(records)
    with open(path, "w") as f:
        json.dump(rows, f, indent=2, default=str)
