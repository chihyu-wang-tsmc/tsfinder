"""PES abstraction and analytic benchmark potentials for saddle-search validation.

A PES is anything exposing energy(x) and gradient(x) on a flat coordinate vector. Analytic
potentials with known critical points let us validate saddle-search algorithms against published
answers before wiring them to DFT or ML (future milestones implement the same protocol).
"""
from __future__ import annotations
from typing import Protocol
import numpy as np


class PES(Protocol):
    def energy(self, x: np.ndarray) -> float: ...
    def gradient(self, x: np.ndarray) -> np.ndarray: ...


class MullerBrown:
    """Standard 2-D Müller-Brown potential with an ANALYTIC gradient.

    Known critical points (verified by direct evaluation of this potential):
      minima:  (-0.558, 1.442), (0.623, 0.028), (-0.050, 0.467)
      saddles: (-0.822, 0.624) V=-40.665 (higher, path-limiting), (0.212, 0.293) V=-72.249
    """
    _A = np.array([-200., -100., -170., 15.])
    _a = np.array([-1., -1., -6.5, 0.7])
    _b = np.array([0., 0., 11., 0.6])
    _c = np.array([-10., -10., -6.5, 0.7])
    _x0 = np.array([1., 0., -0.5, -1.])
    _y0 = np.array([0., 0.5, 1.5, 1.])

    def energy(self, x: np.ndarray) -> float:
        dx, dy = x[0] - self._x0, x[1] - self._y0
        return float(np.sum(self._A * np.exp(self._a * dx**2 + self._b * dx * dy + self._c * dy**2)))

    def gradient(self, x: np.ndarray) -> np.ndarray:
        dx, dy = x[0] - self._x0, x[1] - self._y0
        e = self._A * np.exp(self._a * dx**2 + self._b * dx * dy + self._c * dy**2)
        gx = float(np.sum(e * (2 * self._a * dx + self._b * dy)))
        gy = float(np.sum(e * (self._b * dx + 2 * self._c * dy)))
        return np.array([gx, gy])


class DoubleWell:
    """Trivial 2-D double well V = (x²−1)² + y²: minima at (±1, 0), index-1 saddle at the origin."""
    def energy(self, x: np.ndarray) -> float:
        return float((x[0]**2 - 1.0)**2 + x[1]**2)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return np.array([4.0 * x[0] * (x[0]**2 - 1.0), 2.0 * x[1]])
