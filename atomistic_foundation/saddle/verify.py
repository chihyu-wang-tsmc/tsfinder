"""Stationary-point classifier: is a geometry a minimum, a transition state, or a higher-order saddle
of the PES it is given? Cartesian Hessian (analytic when the PES has a usable one, finite difference
otherwise), translations/rotations projected out, negative vibrational modes counted:
0 = minimum, 1 = true first-order saddle (TS), >=2 = higher-order.

"Exactly one negative Hessian eigenvalue" IS the definition of a TS — a small force plus "above both
endpoints" is suggestive, not proof. The classifier verdicts the PES it is GIVEN: verifying an
ML-found TS against reality means running this on the DFT PES, not the ML one.

Sign counts need no mass-weighting (Sylvester's law of inertia: congruence preserves the signature);
eigenvalues are curvatures in Ha/Angstrom^2, NOT frequencies — cm^-1 needs masses and is out of scope.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .pes import PES
from .minimize import _fmax


@dataclass(frozen=True)
class StationaryPoint:
    fmax: float                    # max per-atom force norm at x
    vib_eigenvalues: np.ndarray    # Hessian eigenvalues on the trans/rot complement (ascending)
    n_negative: int                # 0 = minimum, 1 = TS, >=2 = higher-order saddle
    n_trans_rot: int               # 5 (linear geometry) or 6 (bent); 3 for a single atom
    is_stationary: bool            # fmax < fmax_tol — NEVER hardcoded; mode count is only
                                   # chemically meaningful when this is True
    hessian_source: str            # "analytic" (from pes.hessian) or "finite-difference"
    negative_modes: np.ndarray | None = None  # (n_negative, 3n) unit Cartesian directions, in the
                                   # order of vib_eigenvalues. Reported, never part of the verdict


_REFUSED_ATTR = "_analytic_hessian_refused"


def _is_resource_exhaustion(exc: BaseException) -> bool:
    """Is this failure about the machine, not about the method?

    An analytic Hessian that runs out of GPU memory says nothing about whether that Hessian is
    trustworthy — it says another job was on the card. Latching such a failure as a refusal is how a
    transient neighbour permanently downgraded a 75-atom certification to the 2*3n-gradient
    finite-difference path (2026-09-07). Matched by name and message because the exception types
    live in optional backends (cupy, torch) this module must not import.
    """
    if isinstance(exc, MemoryError):
        return True
    name = type(exc).__name__
    text = f"{name}: {exc}".lower()
    return ("outofmemory" in name.lower()
            or "out of memory" in text
            or "cudaerrormemoryallocation" in text)


def try_analytic_hessian(pes: PES, x: np.ndarray):
    """(H, note) from `pes.hessian` if it has one and it is not refused; (None, note) otherwise.

    Refusal is LATCHED on the PES object. A backend whose analytic Hessian fails the sum rule fails
    it at every geometry — it is a property of the method — and the refusal is not free: measured
    2026-07-30, one refused CPU-PySCF Hessian on 5-atom SiHCl3/def2-SVP costs 121 s (1.42e-02
    Ha/Ang^2 violation; CPU PySCF has no working grid-response path for Hessians). Paying that on
    every certification and on every exact Hessian of a refinement walk is pure waste.

    Consequence worth being explicit about: a PES that is refused once will use finite differences
    for the rest of its life, even if some later geometry would have passed. That is the safe
    direction — finite differences are the trusted path — and it is visible in `hessian_source`.
    """
    if not hasattr(pes, "hessian"):
        return None, "finite-difference"
    latched = getattr(pes, _REFUSED_ATTR, None)
    if latched is not None:
        return None, latched                         # keep saying it was tried and refused
    try:
        return np.asarray(pes.hessian(x)), "analytic"
    except Exception as exc:                         # e.g. AnalyticHessianUnreliable
        if _is_resource_exhaustion(exc):
            raise                                    # a full GPU is not a verdict on the method
        note = f"finite-difference (analytic rejected: {exc.__class__.__name__})"
        try:
            setattr(pes, _REFUSED_ATTR, note)        # frozen/slotted PESs simply re-pay
        except Exception:
            pass
        return None, note


def _trans_rot_basis(x: np.ndarray) -> np.ndarray:
    """Orthonormal basis (n_coords, 5 or 6) of the translation+rotation subspace at geometry x.
    Rank is 6 for a bent molecule, 5 for a linear one (rotation about the axis vanishes); an SVD
    with a singular-value cutoff handles both. Generators about the centroid — the SPAN is what
    matters for the signature, so no mass-weighting."""
    p = x.reshape(-1, 3)
    centroid = p.mean(axis=0)
    cols = []
    for d in range(3):                              # translations
        v = np.zeros_like(p)
        v[:, d] = 1.0
        cols.append(v.reshape(-1))
    for d in range(3):                              # rotations: e_d x (r - centroid)
        e = np.zeros(3)
        e[d] = 1.0
        cols.append(np.cross(e, p - centroid).reshape(-1))
    M = np.stack(cols, axis=1)
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, s > 1e-8]


def _fd_hessian(pes: PES, x: np.ndarray, h: float, *, gradient_map=None) -> np.ndarray:
    """Central-difference Cartesian Hessian (symmetrized). Cost: 2*3n gradient evaluations.
    Shared by the classifier and the saddle refiner (refine.py).

    The 2*3n displaced gradients are mutually INDEPENDENT, so an optional `gradient_map(geometries)
    -> list[gradient]` may evaluate them concurrently (see ts_finder.method.parallel; measured 2.2x
    at 4 workers with CUDA MPS on a 26-atom system). Passing None keeps the sequential path, which
    issues exactly the same gradient calls in exactly the same order as before this parameter
    existed — the numbers are unchanged either way, only the scheduling differs.
    """
    n = x.shape[0]
    displaced = []
    for i in range(n):
        xp = x.copy(); xp[i] += h
        xm = x.copy(); xm[i] -= h
        displaced.append(xp)
        displaced.append(xm)
    if gradient_map is None:
        grads = [np.asarray(pes.gradient(y)) for y in displaced]
    else:
        grads = [np.asarray(g) for g in gradient_map(displaced)]
        if len(grads) != len(displaced):
            raise ValueError(f"gradient_map returned {len(grads)} gradients, "
                             f"expected {len(displaced)}")
    H = np.zeros((n, n))
    for i in range(n):
        H[i] = (grads[2 * i] - grads[2 * i + 1]) / (2 * h)
    return 0.5 * (H + H.T)


def classify_stationary_point(pes: PES, x, *, fmax_tol: float = 0.05, h: float = 0.01,
                              neg_tol: float = 1e-3, use_analytic: bool = True,
                              gradient_map=None) -> StationaryPoint:
    """Classify geometry `x` on `pes`.

    Uses `pes.hessian(x)` (analytic, one solve, no step size) when the PES provides it and
    `use_analytic` is True; otherwise falls back to the finite-difference Hessian (2*3n gradient
    solves, step size `h`). The two are validated to agree (tests + the reaction-4 regression), so
    the verdict is identical — analytic is only cheaper and free of the h-resolution ambiguity that a
    near-zero eigenvalue otherwise carries. `use_analytic=False` forces the finite-difference path
    (used by the consistency tests themselves)."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.shape[0] % 3 != 0:
        raise ValueError(f"x must be a 1-D vector of length 3n; got shape {x.shape}")
    fmax = _fmax(-np.asarray(pes.gradient(x)))

    H = None
    source = "finite-difference"
    if use_analytic:
        # A rejected analytic Hessian must be VISIBLE, never silently swapped: the source string
        # records that the fast path was tried and refused, and the verdict still gets computed
        # from the trustworthy finite-difference Hessian.
        H, source = try_analytic_hessian(pes, x)
    if H is None:
        H = _fd_hessian(pes, x, h, gradient_map=gradient_map)

    B = _trans_rot_basis(x)                          # (n, 5 or 6)
    # Diagonalize H restricted to the ORTHOGONAL COMPLEMENT of trans/rot. Never diagonalize P@H@P
    # and keep the largest-algebraic n_vib eigenvalues: eigvalsh sorts ascending, so a saddle's
    # negative mode sorts BELOW the projected-out ~0 modes and that slice silently drops exactly the
    # mode this module exists to detect (invisible on minima, wrong only at saddles).
    U = np.linalg.svd(B, full_matrices=True)[0]
    Q = U[:, B.shape[1]:]                            # orthonormal basis of the complement
    H_vib = Q.T @ H @ Q
    vib = np.linalg.eigvalsh(H_vib)
    n_negative = int((vib < -neg_tol).sum())
    # The count says "saddle"; only the eigenvector says a saddle of WHAT (see tsfind/modes.py). A
    # second decomposition on purpose: every number the verdict rests on still comes from the line
    # above, bit for bit what it was before directions were recorded.
    negative_modes = (Q @ np.linalg.eigh(H_vib)[1][:, :n_negative]).T

    return StationaryPoint(fmax=fmax, vib_eigenvalues=vib,
                           n_negative=n_negative,
                           n_trans_rot=int(B.shape[1]),
                           is_stationary=bool(fmax < fmax_tol),
                           hessian_source=source,
                           negative_modes=negative_modes)
