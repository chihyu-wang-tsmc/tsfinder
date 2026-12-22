"""L3: per-atom electronic-structure features (invariant scalars). Pure — no torch/pyscf.

These are SCALAR per-atom quantities (rotation/permutation invariant), so using them as node
features preserves the model's equivariance. Computing them from a real calc lives in pipeline/.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np

FEATURE_DIM = 3


@dataclass(frozen=True)
class ElectronicFeatures:
    fod: float           # per-atom fractional occupation density (finite-T, Grimme), sum min(n,1-n)
    s_squared: float     # per-atom spin population |rho_up - rho_down| (unsmeared ground state)
    no_occ_dev: float    # per-atom smeared fractional-occupation deviation sum n*(1-n) — NOT a
                         # ground-state 1-RDM natural-orbital occupation (it is a finite-T quantity)


def assemble(per_atom: Sequence[ElectronicFeatures]) -> np.ndarray:
    return np.array([[f.fod, f.s_squared, f.no_occ_dev] for f in per_atom], dtype=float)
