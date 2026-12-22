"""Pool several seed molecules into one composition-labeled dataset for multi-composition training.

A thin composition over `build_dataset`: no new DFT logic. The per-record composition labels are what
make leave-one-composition-out splitting possible and carry forward to the pretrain campaign. Skips
are aggregated across seeds (composition-tagged), never silently dropped.
"""
from __future__ import annotations
from dataclasses import dataclass
from ts_finder.io.species import Species
from .dataset import build_dataset
from .record import Record


@dataclass(frozen=True)
class MultiDatasetResult:
    records: tuple[Record, ...]
    composition: tuple[str, ...]           # composition name per record, parallel to `records`
    skipped: tuple[tuple[str, str], ...]   # (f"{composition}::{origin}", reason)


def build_multi_dataset(seeds: dict[str, Species], cfg, backend, *,
                        n_perturb: int = 3, n_scan: int = 3, seed_rng: int = 0) -> MultiDatasetResult:
    """Build a DFT-labeled dataset for each named seed and concatenate, tagging composition."""
    records, composition, skipped = [], [], []
    for name, seed in seeds.items():
        res = build_dataset(seed, cfg, backend, n_perturb=n_perturb, n_scan=n_scan, seed_rng=seed_rng)
        for r in res.records:
            records.append(r)
            composition.append(name)
        for origin, reason in res.skipped:
            skipped.append((f"{name}::{origin}", reason))
    return MultiDatasetResult(records=tuple(records), composition=tuple(composition),
                              skipped=tuple(skipped))
