"""ML PES adapter: presents a trained PESModel's energy + autodiff gradient through the PES protocol
so the analytic-validated CI-NEB can run on a LEARNED surface — with NO per-geometry SCF.

Fixed chemical identity (elements); `x` is a flat (3n,) Ångström coordinate vector (same convention as
DFTPES). Energy is the model's (reference-subtracted) scalar; gradient is −forces = ∇E (Ha/Å) via
autodiff. L3 electronic features default to zeros: grounded signal-free on closed-shell geometries
(so no SCF is needed); a caller may pass a fixed (n,3) L3, but per-geometry L3 (which needs an SCF) is
deliberately out of scope — avoiding the SCF is the point.
"""
from __future__ import annotations
from typing import Sequence
import numpy as np
from ..model.pes_model import PESModel, build_batch
from ..model.electronic_features import FEATURE_DIM


class MLPES:
    """PES protocol over a trained PESModel. `x` is a flat (3n,) Ångström coordinate vector."""

    def __init__(self, model: PESModel, symbols: Sequence[str], *, electronic_feat=None):
        self.model = model
        self.symbols = tuple(symbols)
        if electronic_feat is None:
            self._feat = None
        else:
            self._feat = np.asarray(electronic_feat, dtype=float)
            if self._feat.shape != (len(self.symbols), FEATURE_DIM):
                raise ValueError(f"electronic_feat must be {(len(self.symbols), FEATURE_DIM)}, "
                                 f"got {self._feat.shape}")

    def _batch(self, x: np.ndarray):
        n = len(self.symbols)
        pos = np.asarray(x, dtype=float).reshape(n, 3)
        feat = self._feat if self._feat is not None else np.zeros((n, FEATURE_DIM))
        return build_batch(self.symbols, pos, feat)

    def energy(self, x: np.ndarray) -> float:
        return float(self.model.energy(self._batch(x)).detach())

    def gradient(self, x: np.ndarray) -> np.ndarray:
        _, forces = self.model.energy_forces(self._batch(x))   # forces = -∇E (Ha/Å)
        return (-forces).detach().numpy().reshape(-1)          # gradient = ∇E, flat Ha/Å
