"""Training-data record. Pure — no torch/pyscf."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_MR_METHODS = ("casscf", "nevpt2", "caspt2", "dmrg")


@dataclass(frozen=True)
class Record:
    atoms: tuple
    element_desc: np.ndarray
    electronic_feat: np.ndarray
    energy: float
    forces: np.ndarray
    curvature: np.ndarray | None
    level: str
    origin: str
    tags: tuple
    active_space: tuple | None

    def __post_init__(self):
        # MR discipline: an MR result is meaningless without its active space.
        if any(m in self.level.lower() for m in _MR_METHODS) and self.active_space is None:
            raise ValueError(f"MR level '{self.level}' requires active_space=(n_elec, n_orb)")
