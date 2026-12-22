"""FIRE geometry minimizer: relax a molecular geometry downhill on any PES (energy + gradient) until
the max per-atom force is below tolerance. Same FIRE scheme and tuning constants as CI-NEB (neb.py),
stripped to a single point — no band, no spring, no tangent (the initial/max timestep defaults dt0/dtmax
are exposed parameters and default higher than NEB's, since a single point tolerates a larger step).
FIRST-ORDER: converges to a MINIMUM, not a saddle
(climbing to a saddle is CI-NEB's job). `x` is a flat (3n,) Ångström vector (same convention as
DFTPES/MLPES/cineb); all Cartesian DOF are free (translation/rotation gradients are zero, so they do
not drift). Finds a LOCAL minimum (the basin of the initial guess) — not a global-minimum search.
"""
from __future__ import annotations
from dataclasses import dataclass
import warnings
import numpy as np
from .pes import PES


class UnconvergedMinimization(UserWarning):
    """`fire_minimize` hit `max_iter` with the force still above tolerance.

    Exists because the failure mode is SILENT otherwise. `MinimizeResult.converged` has always been
    correct, but a caller that reads only `.x` and `.energy` gets a geometry that is not a stationary
    point and no signal that anything went wrong. That is not hypothetical: rxn 6's IRC forward
    landing was published as a stationary point at +0.230 eV by a script that computed `.converged`
    and never printed it; relaxing it properly gave +0.030 eV, a 0.199 eV error in a reported
    mechanism. The sibling script for rxn 4 printed the status, and its number held.

    A warning rather than an exception: not converging is a legitimate outcome (a scan step, a
    deliberately capped probe), so callers must be able to proceed — they must not be able to proceed
    *unaware*. Silence it with `warnings.simplefilter` where that is genuinely intended.
    """


@dataclass(frozen=True)
class MinimizeResult:
    x: np.ndarray               # (d,) relaxed flat coordinate vector
    energy: float               # Ha at the relaxed geometry
    fmax: float                 # max per-atom force norm at the reported state
    converged: bool             # fmax < fmax_tol — NEVER hardcoded
    iterations: int


def _fmax(force_flat: np.ndarray) -> float:
    return float(np.max(np.linalg.norm(force_flat.reshape(-1, 3), axis=1)))


def fire_minimize(pes: PES, x0, *, fmax_tol: float = 0.05, max_iter: int = 500,
                  dt0: float = 0.1, dtmax: float = 0.3) -> MinimizeResult:
    """Relax `x0` to a local minimum on `pes` via FIRE. Convergence = max per-atom force < fmax_tol."""
    x = np.asarray(x0, dtype=float)
    if x.ndim != 1 or x.shape[0] % 3 != 0:
        raise ValueError(f"x0 must be a 1-D vector of length 3n; got shape {x.shape}")
    x = x.copy()
    vel = np.zeros_like(x)
    dt, a, a_start, f_inc, f_dec, f_a, Np = dt0, 0.1, 0.1, 1.1, 0.5, 0.99, 0
    fmax = float("inf")
    it = 0
    for it in range(max_iter):
        F = -pes.gradient(x)                 # force = -∇E (Ha/Å)
        fmax = _fmax(F)
        if fmax < fmax_tol:                   # checked BEFORE stepping — already-relaxed input exits
            break
        P = float(np.dot(F, vel))
        if P > 0:
            Np += 1
            vel = (1 - a) * vel + a * np.linalg.norm(vel) * (F / (np.linalg.norm(F) + 1e-12))
            if Np > 5:
                dt = min(dt * f_inc, dtmax); a *= f_a
        else:
            vel[:] = 0.0; Np = 0; dt *= f_dec; a = a_start
        vel = vel + dt * F
        x = x + dt * vel
    converged = bool(fmax < fmax_tol)
    if not converged:
        warnings.warn(
            f"fire_minimize did not converge: fmax={fmax:.4g} >= fmax_tol={fmax_tol:g} after "
            f"{it + 1} iterations. The returned geometry is NOT a stationary point; its energy is "
            f"an upper bound on the basin minimum, not a minimum. Raise max_iter, or treat the "
            f"result as unrelaxed.",
            UnconvergedMinimization, stacklevel=2)
    return MinimizeResult(x=x, energy=float(pes.energy(x)), fmax=fmax,
                          converged=converged, iterations=it + 1)
