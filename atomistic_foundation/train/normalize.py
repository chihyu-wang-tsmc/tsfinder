"""Per-element reference (isolated-atom) energies for energy normalization.

Absolute DFT energies are dominated by atomic/core contributions (H2O ≈ -75 Ha) while the
geometry-dependent part is ≈ 0.1 Ha; training on raw energies fails. Subtracting per-element
isolated-atom reference energies leaves the small interaction energy the model should learn.
Forces are unaffected (a per-atom constant has zero gradient). The table below holds only the
ground-state atomic MULTIPLICITIES (physics); the energies themselves are computed by real SCF.
"""
from __future__ import annotations
from typing import Iterable
from ts_finder.io.species import Species
from ts_finder.method.scf import run_scf

# Ground-state atomic spin multiplicities (2S+1) for the anchor elements.
_ATOM_GROUND_MULT = {"H": 2, "C": 3, "N": 4, "O": 3, "F": 2, "Si": 3, "P": 4, "S": 3, "Cl": 2}


def reference_energies(elements: Iterable[str], cfg, backend) -> dict:
    """Isolated-atom total energy per distinct element, at its ground-state multiplicity."""
    refs = {}
    for el in dict.fromkeys(elements):          # distinct, order-preserving
        if el not in _ATOM_GROUND_MULT:
            raise KeyError(f"no ground-state multiplicity known for element {el!r}")
        atom = Species(charge=0, atoms=((el, 0.0, 0.0, 0.0),), mult=_ATOM_GROUND_MULT[el])
        res = run_scf(atom, cfg, backend)
        if not res.converged:
            raise RuntimeError(f"reference_energies: isolated-atom SCF for {el} did not converge")
        refs[el] = float(res.energy)
    return refs
