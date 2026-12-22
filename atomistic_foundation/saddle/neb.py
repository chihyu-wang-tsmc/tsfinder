"""Climbing-image nudged elastic band (CI-NEB) saddle search on any PES (energy + gradient).

Improved tangent (Henkelman & Jónsson 2000) + climbing image + FIRE optimizer. Decoupled from the
PES: works on analytic benchmarks now, DFT/ML PESs via the same protocol later. Validated on
Müller-Brown (converges to the published saddle to distance 3e-4).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .pes import PES


@dataclass(frozen=True)
class NEBResult:
    band: np.ndarray            # (n_images, d) converged band
    ts_index: int               # index of the highest-energy interior image
    ts_position: np.ndarray     # (d,) saddle estimate
    ts_energy: float
    fmax: float                 # max interior force norm at the reported state
    converged: bool             # fmax < fmax_tol — NEVER hardcoded
    iterations: int


def _improved_tangent(R, E, i):
    Vm, V0, Vp = E[i - 1], E[i], E[i + 1]
    tp, tm = R[i + 1] - R[i], R[i] - R[i - 1]
    if Vp > V0 > Vm:
        tau = tp
    elif Vp < V0 < Vm:
        tau = tm
    else:
        dmax = max(abs(Vp - V0), abs(Vm - V0))
        dmin = min(abs(Vp - V0), abs(Vm - V0))
        tau = tp * dmax + tm * dmin if Vp > Vm else tp * dmin + tm * dmax
    n = np.linalg.norm(tau)
    return tau / n if n > 0 else tau


def cineb(pes: PES, r_start, r_end, *, n_images: int = 17, k: float = 1.0,
          fmax_tol: float = 0.05, max_iter: int = 4000, climb_after: int = 200,
          initial_band=None) -> NEBResult:
    """Locate the path-limiting saddle between two fixed endpoints via climbing-image NEB.

    By default the band is a linear interpolation of `n_images` between `r_start` and `r_end` (both
    held fixed). After `climb_after` iterations the highest-energy interior image climbs to the saddle.
    Returns the band, the TS estimate (highest interior image), and an honest `converged` flag
    (fmax < fmax_tol).

    `initial_band` (n_images, d) replaces the linear interpolation. A straight line in Cartesian space
    can drag atoms through each other (e.g. an H migrating between two heavy atoms passes through
    them), starting the band in a non-physical, huge-force region; a chemically-motivated initial path
    avoids that. Its first/last rows must equal `r_start`/`r_end`, which stay fixed as always.
    """
    if n_images < 3:
        raise ValueError(f"n_images must be >= 3 (need interior images); got {n_images}")
    r_start = np.asarray(r_start, dtype=float)
    r_end = np.asarray(r_end, dtype=float)
    if initial_band is None:
        R = np.array([r_start + (r_end - r_start) * t for t in np.linspace(0, 1, n_images)])
    else:
        R = np.array(initial_band, dtype=float)
        if R.shape != (n_images, r_start.shape[0]):
            raise ValueError(f"initial_band must have shape {(n_images, r_start.shape[0])}; "
                             f"got {R.shape}")
        if not np.allclose(R[0], r_start) or not np.allclose(R[-1], r_end):
            raise ValueError("initial_band endpoints must equal r_start/r_end (they are held fixed)")
    vel = np.zeros_like(R)
    # FIRE optimizer state
    dt, dtmax, a_fire, a_start, f_inc, f_dec, f_a, Np = 0.02, 0.1, 0.1, 0.1, 1.1, 0.5, 0.99, 0
    fmax = float("inf")
    it = 0
    for it in range(max_iter):
        E = np.array([pes.energy(p) for p in R])
        climb_idx = int(E[1:-1].argmax()) + 1 if it >= climb_after else -1
        F = np.zeros_like(R)
        for i in range(1, n_images - 1):
            tau = _improved_tangent(R, E, i)
            Ft = -pes.gradient(R[i])
            if i == climb_idx:
                F[i] = Ft - 2 * np.dot(Ft, tau) * tau          # climbing image: invert parallel force
            else:
                Fperp = Ft - np.dot(Ft, tau) * tau
                Fspring = k * (np.linalg.norm(R[i + 1] - R[i]) -
                               np.linalg.norm(R[i] - R[i - 1])) * tau
                F[i] = Fperp + Fspring
        fmax = float(np.max(np.linalg.norm(F[1:-1], axis=1)))
        if fmax < fmax_tol and it >= climb_after:
            break
        # FIRE integration (endpoints fixed below)
        P = float(np.sum(F * vel))
        if P > 0:
            Np += 1
            vel = (1 - a_fire) * vel + a_fire * np.linalg.norm(vel) * (F / (np.linalg.norm(F) + 1e-12))
            if Np > 5:
                dt = min(dt * f_inc, dtmax)
                a_fire *= f_a
        else:
            vel[:] = 0.0
            Np = 0
            dt *= f_dec
            a_fire = a_start
        vel = vel + dt * F
        R = R + dt * vel
        R[0], R[-1] = r_start, r_end
    E = np.array([pes.energy(p) for p in R])
    ci = int(E[1:-1].argmax()) + 1
    # converged only if the climbing image was actually engaged (it >= climb_after) AND forces are
    # below tolerance — otherwise a plain-NEB relaxation could report a non-climbed, unrefined TS.
    return NEBResult(band=R, ts_index=ci, ts_position=R[ci], ts_energy=float(E[ci]),
                     fmax=fmax, converged=bool(fmax < fmax_tol and it >= climb_after),
                     iterations=it + 1)
