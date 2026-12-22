"""An OMol25 (eSEN / UMA) surface behind the project's PES protocol: energy in Ha, gradient in Ha/A.

Same interface as CorrectedPES (p4a_eval), so every existing stage -- the restrained drive, Bofill
refinement, the classifier, the connectivity screen -- runs on it unchanged. That is the point: the
2026-08-07 probe showed the surface is a swappable component, so swapping it should cost one import.

Level of theory is wB97M-V/def2-TZVPD, NOT our B3LYP-D3(BJ)/def2-TZVP target, so absolute barriers
from this surface are at a different level. Geometry and same-reaction conformer ordering are what it
is being used for; DFT still certifies everything.
"""
import numpy as np

EV = 27.2114


class ESENPES:
    """OMol25 model as a PES. One-geometry cache, matching CorrectedPES's contract."""

    def __init__(self, syms, model="esen-sm-conserving-all-omol", device="cuda", charge=0, spin=1):
        from ase import Atoms
        from fairchem.core import FAIRChemCalculator, pretrained_mlip
        unit = pretrained_mlip.get_predict_unit(model, device=device)
        try:
            self.calc = FAIRChemCalculator(unit, task_name="omol")
        except TypeError:
            self.calc = FAIRChemCalculator(unit)
        self._Atoms = Atoms
        self.syms = list(syms)
        self.charge, self.spin = charge, spin
        self.name = model
        self._key = self._e = self._g = None
        self.n_calls = 0

    def _eval(self, x):
        key = np.asarray(x, float).tobytes()
        if key == self._key:
            return
        a = self._Atoms(symbols=self.syms, positions=np.asarray(x, float).reshape(-1, 3))
        a.info["charge"], a.info["spin"] = self.charge, self.spin
        a.calc = self.calc
        self._e = float(a.get_potential_energy()) / EV
        self._g = -np.asarray(a.get_forces(), float).reshape(-1) / EV
        self._key = key
        self.n_calls += 1

    def energy(self, x):
        self._eval(x)
        return self._e

    def gradient(self, x):
        self._eval(x)
        return self._g.copy()
