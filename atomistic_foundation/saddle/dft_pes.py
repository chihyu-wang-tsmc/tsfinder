"""DFT PES adapter: presents the quantum-chemistry backend's energy + gradient through the PES
protocol so the analytic-validated CI-NEB can operate on a real molecular surface.

Fixed chemical identity (elements, charge, spin); the saddle search varies only geometry. Coordinates
are a flat (3n,) Ångström vector; energy is Ha, gradient is Ha/Ångström. NOTE: energy() and gradient()
each run an INDEPENDENT SCF — a combined energy+gradient primitive and geometry caching are deferred
to the real-reaction milestone, where NEB cost (thousands of SCFs) actually bites.
"""
from __future__ import annotations
from collections import OrderedDict
from typing import Sequence
import numpy as np
from ts_finder.io.species import Species
from ts_finder.method.scf import run_scf
from ts_finder.method.gradient import compute_gradient, energy_and_gradient
from ts_finder.method.hessian import hessian_matrix

_ANGSTROM_PER_BOHR = 0.52917721   # 1 Bohr = 0.529 Å; Ha/Bohr ÷ (Å/Bohr) = Ha/Ångström


class DFTPES:
    """PES protocol over a DFT backend. `x` is a flat (3n,) Ångström coordinate vector."""

    def __init__(self, symbols: Sequence[str], cfg, backend, *, charge: int = 0, mult: int = 1):
        self.symbols = tuple(symbols)
        self.cfg = cfg
        self.backend = backend
        self.charge = charge
        self.mult = mult

    def _species(self, x: np.ndarray) -> Species:
        pos = np.asarray(x, dtype=float).reshape(len(self.symbols), 3)
        atoms = tuple((s, float(p[0]), float(p[1]), float(p[2]))
                      for s, p in zip(self.symbols, pos))
        return Species(self.charge, atoms, self.mult)

    def energy(self, x: np.ndarray) -> float:
        res = run_scf(self._species(x), self.cfg, self.backend)
        if not res.converged:                       # run_scf does NOT raise — flag honestly here
            raise RuntimeError("DFTPES.energy: SCF did not converge at the requested geometry")
        return float(res.energy)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        g = compute_gradient(self._species(x), self.cfg, self.backend)   # (n,3) Ha/Bohr; raises if n/c
        return (np.asarray(g) / _ANGSTROM_PER_BOHR).reshape(-1)          # flat Ha/Ångström

    def hessian(self, x: np.ndarray) -> np.ndarray:
        """Analytic Cartesian Hessian, (3n,3n) Ha/Ångström^2. The classifier prefers this over its
        finite-difference fallback when present (no step size, ~1 solve instead of 2*3n)."""
        return hessian_matrix(self._species(x), self.cfg, self.backend)


class CachedDFTPES(DFTPES):
    """DFTPES with a geometry cache: one SCF yields energy AND gradient, and repeat queries at the
    same geometry (and the NEB's fixed endpoints) cost nothing. `scf_solves` counts real solves so
    the cache's effect — and the true DFT cost — can be measured honestly.
    """

    def __init__(self, symbols: Sequence[str], cfg, backend, *, charge: int = 0, mult: int = 1,
                 max_cache: int = 256):
        super().__init__(symbols, cfg, backend, charge=charge, mult=mult)
        self._cache: "OrderedDict[bytes, tuple[float, np.ndarray]]" = OrderedDict()
        self._max_cache = max_cache
        self.scf_solves = 0

    def _get(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        key = np.asarray(x, dtype=float).tobytes()
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        e, g = energy_and_gradient(self._species(x), self.cfg, self.backend)   # Ha, Ha/Bohr (n,3)
        val = (float(e), (np.asarray(g) / _ANGSTROM_PER_BOHR).reshape(-1))      # Ha, flat Ha/Å
        self._cache[key] = val
        self._cache.move_to_end(key)
        if len(self._cache) > self._max_cache:
            self._cache.popitem(last=False)
        self.scf_solves += 1
        return val

    def energy(self, x: np.ndarray) -> float:
        return self._get(x)[0]

    def gradient(self, x: np.ndarray) -> np.ndarray:
        # copy so a caller mutating the result in place cannot corrupt the cached master
        # (matches DFTPES.gradient, which returns a fresh array each call)
        return self._get(x)[1].copy()
