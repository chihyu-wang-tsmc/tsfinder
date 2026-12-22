"""Stage 1 — the restrained continuation drive, then eigenvector-following refinement.

Why a continuation and not a band method. A learned surface is trustworthy near the data it saw and
invents structure where it is extrapolating; a band method places images by interpolation into
regions nobody validated and then *maximises over the whole band*, so one phantom wall anywhere
beats the real saddle. Measured: a warm band threaded through the true transition state reproduced
the real channel to 0.02 eV and still failed, because the interpolated half carried a +14.5 eV
phantom.

A drive cannot do that. Each point is relaxed **starting from the previous relaxed point**, so the
walk stays in the physical valley by construction and never queries the extrapolation regions. That
chaining is the whole reason a scan is a path rather than a row of unrelated points; tighten the
tolerance if the path looks rough, never the chaining.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tsfind.geometry import EV, distances, fingerprint

#: Restraint stiffness (Ha/A^2) and point count used for every production run in this project.
DEFAULT_K = 8.0
DEFAULT_POINTS = 13


class Restrained:
    """Harmonic bond restraints layered over any PES.

    Only the driven bonds are restrained; every other degree of freedom relaxes freely, which is
    what lets the molecule find its own way over the pass instead of being dragged there.
    """

    def __init__(self, pes, pairs, targets, k: float = DEFAULT_K):
        self.pes = pes
        self.idx = [(a - 1, b - 1) for a, b in pairs]     # map numbers are 1-based
        self.t = list(targets)
        self.k = float(k)

    def _terms(self, x):
        p = np.asarray(x, float).reshape(-1, 3)
        return [(i, j, p[i] - p[j], float(np.linalg.norm(p[i] - p[j])), t)
                for (i, j), t in zip(self.idx, self.t)]

    def energy(self, x) -> float:
        e = float(self.pes.energy(x))
        for _, _, _, d, t in self._terms(x):
            e += 0.5 * self.k * (d - t) ** 2
        return e

    def gradient(self, x) -> np.ndarray:
        g = np.asarray(self.pes.gradient(x), float).copy().reshape(-1, 3)
        for i, j, v, d, t in self._terms(x):
            u = v / d
            g[i] += self.k * (d - t) * u
            g[j] -= self.k * (d - t) * u
        return g.reshape(-1)


@dataclass
class DriveResult:
    x_top: np.ndarray
    x_seed: np.ndarray
    energies: np.ndarray
    top_index: int
    barrier_estimate: float                       # eV above the starting point, on THIS surface
    path: list[np.ndarray] = field(default_factory=list)
    fingerprints: list[list[float]] = field(default_factory=list)
    refine_converged: bool = False
    refine_steps: int = 0
    intermediate_ok: bool = True                  # the free four-centre diagnostic
    diagnostic: str = ""


def _intermediate_check(rx, x_top) -> tuple[bool, str]:
    """The free diagnostic: at a genuine four-centre guess EVERY changing bond is intermediate.

    A breaking bond still sitting at its equilibrium length means the drive found a shortcut, and
    that is visible here — before any refinement is paid for. Two reactions in this project each
    cost a wasted refinement before this check existed.
    """
    msgs = []
    ok = True
    for pair in rx.changing:
        d = distances(x_top, [pair])[0]
        scale = rx.bond_scale(pair)
        ratio = d / scale
        if ratio < 1.05:
            ok = False
            msgs.append(f"{pair[0]}-{pair[1]} still at equilibrium ({d:.2f} A, {ratio:.2f}x r_cov)")
        elif ratio > 2.4:
            ok = False
            msgs.append(f"{pair[0]}-{pair[1]} already fully broken ({d:.2f} A, {ratio:.2f}x r_cov)")
    return ok, "; ".join(msgs) or "all changing bonds intermediate"


def run_drive(pes, rx, x_react, x_prod, *, n_points: int = DEFAULT_POINTS, k: float = DEFAULT_K,
              policy: str = "auto", fmax: float = 0.01, max_iter: int = 300,
              refine: bool = True, refine_fmax: float = 0.01, refine_steps: int = 40,
              use_analytic: bool = False, checkpoint=None, log=print) -> DriveResult:
    """Drive `x_react` to `x_prod` along the mapped bonds, then refine the top to a saddle.

    `checkpoint` is an optional `tsfind.run.Checkpoint`; when given, completed points survive an
    interruption and a re-run resumes rather than repeating DFT.
    """
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import refine_saddle

    pairs = rx.drive_pairs(policy)
    start = distances(x_react, pairs)
    end = distances(x_prod, pairs)
    log(f"  drive {len(pairs)} bond(s), {n_points} points, K={k}: "
        + ", ".join(f"{a}-{b} {s:.2f}->{e:.2f}" for (a, b), s, e in zip(pairs, start, end)))

    x = np.asarray(x_react, float).reshape(-1).copy()
    e0 = pes.energy(x)
    path, energies = [], []
    for n in range(n_points):
        f = n / (n_points - 1)
        targets = [a + f * (b - a) for a, b in zip(start, end)]
        cached = checkpoint.get(f"drive_x_{n}") if checkpoint else None
        if cached is not None:
            x = cached
            e = float(checkpoint.get(f"drive_e_{n}"))
        else:
            res = fire_minimize(Restrained(pes, pairs, targets, k), x, fmax_tol=fmax,
                                max_iter=max_iter)
            x = res.x
            e = pes.energy(x)
            if checkpoint:
                checkpoint.put(f"drive_x_{n}", x, f"drive_e_{n}", e)
            log(f"  [{n:2d}] dE={(e - e0) * EV:+7.3f} eV  {fingerprint(x, rx.fingerprint_pairs)}"
                f"  ({res.iterations} it{'' if res.converged else ', NOT converged'})")
        path.append(x.copy())
        energies.append(e)

    energies = np.asarray(energies)
    top = int(np.argmax(energies))
    x_top = path[top]
    ok, diag = _intermediate_check(rx, x_top)
    log(f"  top at point {top}/{n_points - 1}, dE={(energies[top] - e0) * EV:+.3f} eV")
    log(f"  four-centre diagnostic: {'PASS' if ok else 'FAIL'} — {diag}")
    if top in (0, n_points - 1):
        ok = False
        diag += "; top is an endpoint — the drive never crossed a barrier"
        log("  WARNING: the maximum is an endpoint, so no interior saddle was bracketed")

    x_seed, conv, steps = x_top, False, 0
    if refine:
        cached = checkpoint.get("drive_seed") if checkpoint else None
        if cached is not None:
            x_seed, conv, steps = cached, True, int(checkpoint.get("drive_seed_steps") or 0)
        else:
            res = refine_saddle(pes, x_top, fmax_tol=refine_fmax, max_steps=refine_steps,
                                hessian_recompute=5, use_analytic=use_analytic)
            x_seed, conv, steps = res.x, bool(res.converged), int(res.steps)
            if checkpoint:
                checkpoint.put("drive_seed", x_seed, "drive_seed_steps", steps)
            log(f"  refine: {'converged' if conv else 'NOT converged'} in {steps} steps, "
                f"fmax={res.fmax:.4f}")

    return DriveResult(
        x_top=x_top, x_seed=x_seed, energies=energies, top_index=top,
        barrier_estimate=float((energies[top] - e0) * EV),
        path=path, fingerprints=[fingerprint(p, rx.fingerprint_pairs) for p in path],
        refine_converged=conv, refine_steps=steps, intermediate_ok=ok, diagnostic=diag,
    )
