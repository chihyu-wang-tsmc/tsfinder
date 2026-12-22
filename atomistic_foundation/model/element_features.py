"""L2: continuous physical element descriptor (alchemical embedding). Pure — no torch/pyscf."""
from __future__ import annotations
import numpy as np

# (Z, period, group, valence_electrons, covalent_radius[Angstrom])
_TABLE = {
    "H": (1,1,1,1,0.31), "He":(2,1,18,2,0.28),
    "Li":(3,2,1,1,1.28), "Be":(4,2,2,2,0.96), "B":(5,2,13,3,0.84), "C":(6,2,14,4,0.76),
    "N":(7,2,15,5,0.71), "O":(8,2,16,6,0.66), "F":(9,2,17,7,0.57), "Ne":(10,2,18,8,0.58),
    "Na":(11,3,1,1,1.66),"Mg":(12,3,2,2,1.41),"Al":(13,3,13,3,1.21),"Si":(14,3,14,4,1.11),
    "P":(15,3,15,5,1.07),"S":(16,3,16,6,1.05),"Cl":(17,3,17,7,1.02),"Ar":(18,3,18,8,1.06),
    "Ge":(32,4,14,4,1.20),"Se":(34,4,16,6,1.20),"Br":(35,4,17,7,1.20),
}
# normalization constants (max over table) so each component is ~[0,1]
_ZMAX, _GRPMAX, _VALMAX, _RCOVMAX = 35.0, 18.0, 8.0, 1.66


def element_descriptor(symbol: str) -> np.ndarray:
    if symbol not in _TABLE:
        raise KeyError(f"element not in descriptor table: {symbol}")
    z, _, group, valence, rcov = _TABLE[symbol]
    return np.array([z / _ZMAX, group / _GRPMAX, valence / _VALMAX, rcov / _RCOVMAX], dtype=float)
