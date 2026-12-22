# gpu_dft_diagnose/report/csv.py
from __future__ import annotations
import csv
from pathlib import Path
from gpu_dft_diagnose.runner.records import RunRecord


def write_csv(records, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RunRecord.FIELDS)
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_row())


def read_rows(path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))
