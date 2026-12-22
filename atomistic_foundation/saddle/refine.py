"""Saddle refiner: Hessian mode-following (eigenvector-following) from a near-ridge guess to a
first-order saddle of the PES it is given. Projected-Hessian Newton steps — UPHILL along the
negative mode, downhill along the rest — with a trust radius. The last-mile tool: something cheap
(a scan, a band) gets near the ridge; this walks the REAL surface's curvature to the saddle.

Converges to A first-order saddle near its start — NOT "the right TS" globally: a bad start refines
to a different saddle or none. `converged` means STATIONARY (small force) — a start at/near a
minimum returns converged with steps=0; certification of the saddle index is the classifier's job
(run verify.classify_stationary_point on the result); relevance is the surrounding workflow's.
Known limitation (standard for eigenvector-following): at a symmetric start where the lowest mode's
gradient component vanishes, the forced-uphill branch has nothing to climb and the walk stalls to an
honest converged=False — break the symmetry with a small nudge.

Grounded (SiHCl3 -> SiCl2 + HCl, pbe/def2-svp): from the linear-path top, 4 steps / 155 SCFs to a
verified TS (fmax 0.0142, exactly one negative mode). Cost per step = one projected Hessian
(2*3n gradient evaluations) + one gradient for the post-step fmax.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .pes import PES
from .minimize import _fmax
from .verify import _fd_hessian, _trans_rot_basis, try_analytic_hessian


@dataclass(frozen=True)
class RefineResult:
    x: np.ndarray               # (d,) final geometry
    energy: float               # PES energy at x
    fmax: float                 # max per-atom force norm AT x (recomputed after the last step)
    converged: bool             # fmax < fmax_tol — NEVER hardcoded
    steps: int                  # mode-following steps taken
    exact_hessians: int         # exact Hessians actually built (the cost that matters)
    final_spectrum: np.ndarray | None = None   # projected eigenvalues of the LAST working Hessian.
                                # INFORMATIONAL ONLY — measured 2026-07-29: on a genuine certified
                                # TS this Bofill-updated spectrum showed n_neg=4 (three spurious
                                # soft negatives from update drift) where the exact Hessian gives
                                # n_neg=1. Using it as a discard filter would throw away real TSs.
                                # Certification always builds its own exact Hessian.
    hessian_source: str = "finite-difference"  # "analytic", "finite-difference", or "mixed" if the
                                # analytic path was rejected part-way. Never silently swapped: the
                                # cost model and the h-dependence of the walk differ between them.


def _bofill_update(H: np.ndarray, dx: np.ndarray, dg: np.ndarray) -> np.ndarray:
    """Bofill quasi-Newton update: the SR1/PSB mix used for SADDLE searches.

    NOT BFGS — BFGS enforces positive-definiteness, which would destroy the negative eigenvalue that
    mode-following exists to follow. SR1 is accurate but blows up as its denominator vanishes; PSB is
    stable but slower; phi interpolates by how nearly singular SR1 is.

    Returns H unchanged when the step or the secant residual underflows — a nan here would silently
    poison every later step instead of failing loudly. (Note the `ee` branch covers both an
    already-satisfied secant condition AND a residual too small to resolve; in the latter corner the
    secant condition is left violated at the ~1e-6 level, which is below anything the walk resolves.)
    """
    e = dg - H @ dx
    dxdx = float(dx @ dx)
    ee = float(e @ e)
    if dxdx < 1e-12 or ee < 1e-12:
        return H
    edx = float(e @ dx)
    phi = edx * edx / (ee * dxdx)                    # in [0, 1]; 1 => trust SR1 fully
    sr1 = np.outer(e, e) / edx if abs(edx) > 1e-12 else np.zeros_like(H)
    psb = ((np.outer(e, dx) + np.outer(dx, e)) / dxdx
           - edx * np.outer(dx, dx) / (dxdx * dxdx))
    H_new = H + phi * sr1 + (1.0 - phi) * psb
    return 0.5 * (H_new + H_new.T)                   # symmetrize against round-off drift


def _exact_hessian(pes: PES, x: np.ndarray, h: float, *, use_analytic: bool, gradient_map):
    """The refiner's exact Hessian: analytic if the PES offers a usable one, finite difference
    otherwise. Returns (H, source).

    M26 (2026-07-30). The refiner was deliberately PES-agnostic — an ML PES has no `hessian` — and
    the analytic DFT path was rejected by its sum-rule guard until grid response was enabled (M25).
    Both reasons to stay on finite differences are gone for DFT and still hold for everything else,
    so this dispatches per-PES instead of choosing once. On 26 atoms that is 194 s instead of 966 s
    per exact Hessian, which is the refiner's dominant cost whenever Bofill refreshes.

    A rejected analytic Hessian is NOT fatal here: falling back is exactly what the guard is for.
    `try_analytic_hessian` latches the refusal onto the PES so the wasted solve is paid at most once
    (121 s on the CPU backend, which refuses every time) instead of once per exact Hessian.
    """
    if use_analytic:
        H, _ = try_analytic_hessian(pes, x)
        if H is not None:
            return H, "analytic"
    return _fd_hessian(pes, x, h, gradient_map=gradient_map), "finite-difference"


def _projected_modes(H: np.ndarray, x: np.ndarray):
    """(lambda, V, Q) for the Hessian projected onto the trans/rot complement (see verify.py)."""
    B = _trans_rot_basis(x)
    U = np.linalg.svd(B, full_matrices=True)[0]
    Q = U[:, B.shape[1]:]
    lam, V = np.linalg.eigh(Q.T @ H @ Q)
    return lam, V, Q


def refine_saddle(pes: PES, x0, *, fmax_tol: float = 0.02, max_steps: int = 20,
                  trust: float = 0.25, h: float = 0.01, eig_floor: float = 0.02,
                  hessian_recompute: int | None = None,
                  mode_overlap_tol: float = 0.5, gradient_map=None,
                  use_analytic: bool = True) -> RefineResult:
    """Walk `x0` to a nearby stationary point by mode-following (certify the saddle index with the
    classifier). Convergence = max per-atom force < fmax_tol at the RETURNED geometry.

    `hessian_recompute=None` (default) builds an exact finite-difference Hessian every step — the
    original, bit-for-bit behaviour. `hessian_recompute=k` builds one exactly, then Bofill-updates it
    from gradient differences, refreshing exactly every k-th step. That turns per-step cost from
    2*3n gradients into ONE, which is what makes 26+ atom systems affordable; on a 26-atom molecule
    a finite-difference Hessian is 156 gradients.

    Exact Hessians come from `pes.hessian` when the PES provides one and it passes its own guard
    (DFT since M25: 194 s vs 966 s at 26 atoms), otherwise from finite differences (every ML PES,
    and any backend whose analytic Hessian is refused). `use_analytic=False` forces finite
    differences; `hessian_source` on the result records which was actually used.

    Two guards discard a bad update and pay for an exact Hessian instead: the followed mode rotating
    away from the previous one (overlap < `mode_overlap_tol`), and a step that raises fmax.
    `exact_hessians` reports how often that happened — a degrading update makes the speedup
    disappear rather than being hidden.

    LIMITATION (measured, not theoretical): neither guard detects a Hessian with the right
    eigenvectors and inertia but the wrong SCALE, which is Bofill's realistic drift mode. Such a
    Hessian yields steps that are merely too small, so fmax never rises and the mode never rotates;
    the walk then stalls and returns an honest `converged=False` after `max_steps`. Small `k`
    (~5) bounds the drift by refreshing before it accumulates; large `k` risks the stall.
    """
    x = np.asarray(x0, dtype=float)
    if x.ndim != 1 or x.shape[0] % 3 != 0:
        raise ValueError(f"x0 must be a 1-D vector of length 3n; got shape {x.shape}")
    if hessian_recompute is not None and hessian_recompute < 1:
        raise ValueError(f"hessian_recompute must be >= 1 or None; got {hessian_recompute}")
    x = x.copy()
    g = np.asarray(pes.gradient(x))
    fmax = _fmax(-g)
    steps = 0
    exact_hessians = 0
    sources: set[str] = set()
    H = None
    v_follow = None             # Cartesian direction of the mode being followed, previous iteration
    force_exact = False         # set when an update misbehaved; makes the retry exact
    while fmax >= fmax_tol and steps < max_steps:
        exact = (hessian_recompute is None or H is None or force_exact
                 or steps % hessian_recompute == 0)
        force_exact = False
        if exact:
            H, src = _exact_hessian(pes, x, h, use_analytic=use_analytic,
                                    gradient_map=gradient_map)
            use_analytic = use_analytic and src == "analytic"   # latch off after one refusal
            sources.add(src)
            exact_hessians += 1
        lam, V, Q = _projected_modes(H, x)
        v_now = Q @ V[:, 0]                          # the mode the walk climbs
        if not exact and v_follow is not None and abs(float(v_follow @ v_now)) < mode_overlap_tol:
            # The followed mode ROTATED away from the one we were climbing — the failure that
            # actually matters, because mode-following then walks uphill along the wrong coordinate.
            # NOTE: deliberately NOT a negative-mode COUNT check. The count legitimately changes
            # (the forced-uphill branch starts with none and grows one as the walk enters the
            # barrier); guarding on the count discards correct updates at exactly that transition.
            H, src = _exact_hessian(pes, x, h, use_analytic=use_analytic,
                                    gradient_map=gradient_map)
            use_analytic = use_analytic and src == "analytic"   # latch off after one refusal
            sources.add(src)
            exact_hessians += 1
            exact = True
            lam, V, Q = _projected_modes(H, x)
            v_now = Q @ V[:, 0]
        v_follow = v_now
        gv = V.T @ (Q.T @ g)
        # Newton step per mode; |lambda| floored so flat modes cannot blow the step up
        lam_safe = np.where(np.abs(lam) < eig_floor, np.sign(lam + 1e-30) * eig_floor, lam)
        if lam[0] > -1e-3:
            # no negative mode yet (flat/uphill start): force UPHILL along the lowest mode,
            # downhill along the rest, until real negative curvature appears
            dq = -gv / np.abs(lam_safe)
            dq[0] = +gv[0] / np.abs(lam_safe[0])
        else:
            dq = -gv / lam_safe                      # natural Newton: uphill along the negative mode
        step = Q @ (V @ dq)
        norm = np.linalg.norm(step)
        if norm > trust:
            step *= trust / norm
        x_prev, g_prev, fmax_prev = x, g, fmax
        x = x + step
        steps += 1
        g = np.asarray(pes.gradient(x))              # one gradient per step; reused next iteration
        fmax = _fmax(-g)                             # always describes the CURRENT x
        if not exact and fmax > fmax_prev:
            # the updated Hessian produced a step that made things worse: back it out and retry from
            # the previous geometry with an exact Hessian. Only UPDATED steps are ever backed out, so
            # every retry makes real progress and this cannot ping-pong.
            x, g, fmax = x_prev, g_prev, fmax_prev
            steps -= 1
            force_exact = True
            continue
        if hessian_recompute is not None:
            H = _bofill_update(H, x - x_prev, g - g_prev)
    spectrum = None
    if H is not None:
        lam_f, _, _ = _projected_modes(H, x)
        spectrum = lam_f
    source = ("mixed" if len(sources) > 1 else
              next(iter(sources)) if sources else "finite-difference")
    return RefineResult(x=x, energy=float(pes.energy(x)), fmax=fmax,
                        converged=bool(fmax < fmax_tol), steps=steps,
                        exact_hessians=exact_hessians, final_spectrum=spectrum,
                        hessian_source=source)
