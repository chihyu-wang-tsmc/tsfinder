"""Geometry sampler: equilibrium + non-equilibrium (bond-scan, perturbation). Pure numpy."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ts_finder.io.species import Species


@dataclass(frozen=True)
class SampledGeom:
    atoms: tuple
    origin: str


def _coords(species) -> np.ndarray:
    return np.array([a[1:] for a in species.atoms], dtype=float)


def _atoms(species, xyz) -> tuple:
    return tuple((s, float(x), float(y), float(z))
                 for (s, *_), (x, y, z) in zip(species.atoms, xyz))


def sample_geometries(species: Species, n_perturb: int = 3, n_scan: int = 3,
                      seed: int = 0) -> list[SampledGeom]:
    rng = np.random.default_rng(seed)
    x0 = _coords(species)
    out = [SampledGeom(_atoms(species, x0), "equilibrium")]
    # bond-scan: scale the first bond vector by factors around 1
    if len(x0) >= 2:
        for f in np.linspace(0.85, 1.15, n_scan):
            x = x0.copy()
            x[1] = x[0] + f * (x0[1] - x0[0])
            out.append(SampledGeom(_atoms(species, x), "bond_scan"))
    # random perturbations (non-equilibrium)
    for _ in range(n_perturb):
        x = x0 + rng.normal(scale=0.1, size=x0.shape)
        out.append(SampledGeom(_atoms(species, x), "perturbation"))
    return out
