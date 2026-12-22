"""End-to-end dataset builder: sample -> DFT-label -> Record, with honest skip-accounting."""
from __future__ import annotations
from dataclasses import dataclass
from ts_finder.io.species import Species
from .sampler import sample_geometries
from .adapters import species_from_sampled
from .labeler import dft_label
from .record import Record


@dataclass(frozen=True)
class DatasetResult:
    records: tuple[Record, ...]
    skipped: tuple[tuple[str, str], ...]   # (origin, reason) for each non-converged geometry


def build_dataset(seed: Species, cfg, backend, n_perturb: int = 3, n_scan: int = 3,
                  seed_rng: int = 0, tags=()) -> DatasetResult:
    """Sample geometries from `seed`, DFT-label each; collect Records, record failures.

    A geometry whose SCF does not converge (dft_label raises RuntimeError) is recorded in
    `skipped` with its origin and the error message — never silently dropped. Deterministic
    for a fixed seed_rng.
    """
    records, skipped = [], []
    for g in sample_geometries(seed, n_perturb=n_perturb, n_scan=n_scan, seed=seed_rng):
        sp = species_from_sampled(seed, g)
        try:
            records.append(dft_label(sp, cfg, backend, origin=g.origin, tags=tags))
        except RuntimeError as e:
            skipped.append((g.origin, str(e)))
    return DatasetResult(records=tuple(records), skipped=tuple(skipped))
