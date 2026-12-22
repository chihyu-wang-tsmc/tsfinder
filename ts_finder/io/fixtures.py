"""Canonical small fixtures (geometry defined once). No pyscf import."""
from __future__ import annotations
from .species import Species

_CH4_CH3S = (
    ("C", 0.0, 0.0, 0.0), ("H", 0.63, 0.63, 0.63), ("H", -0.63, -0.63, 0.63),
    ("H", -0.63, 0.63, -0.63), ("H", 0.63, -0.63, -0.63),
    ("C", 4.0, 0.0, 0.0), ("H", 3.6, 1.0, 0.0), ("H", 3.6, -0.5, 0.87),
    ("H", 3.6, -0.5, -0.87), ("S", 5.8, 0.0, 0.0),
)

_SIH4 = (
    ("Si", 0.0, 0.0, 0.0), ("H", 0.86, 0.86, 0.86), ("H", -0.86, -0.86, 0.86),
    ("H", -0.86, 0.86, -0.86), ("H", 0.86, -0.86, -0.86),
)


def ch4_ch3s() -> Species:
    """CH4 + CH3S. reactant complex — 35 e-, neutral, doublet."""
    return Species(charge=0, atoms=_CH4_CH3S, mult=2)


def sih4() -> Species:
    """Silane SiH4 — 18 e-, neutral, singlet (Si in-domain sanity)."""
    return Species(charge=0, atoms=_SIH4, mult=1)
