"""Analytic nuclear Hessian (second derivative of the energy w.r.t. atomic positions) of the
converged RKS/UKS+RI state.

WHY this exists (see the envelope-theorem picture): E(x) = min_C E(C,x) is a bilevel value function.
The gradient is the free envelope-theorem term (no response of C needed) — cheap, already analytic in
gradient.py. The Hessian is NOT free: it needs dC*/dx, the coupled-perturbed-SCF response, which the
quantum-chemistry backend solves internally when you ask for mf.Hessian(). That replaces the
finite-difference Hessian (2*3n gradient solves; on 26 atoms ~33 min) with a single analytic solve,
AND removes the finite-difference step size h entirely — so a near-zero eigenvalue is resolved to SCF
accuracy instead of to O(gradient_noise / h), which is the ambiguity that cost hours on reaction 4.

Certification is the one verdict this project does not approximate, so this is validated against the
finite-difference Hessian before it is trusted (tests/ + the reaction-4 regression).
"""
from __future__ import annotations
import numpy as np
from ..io.species import Species
from .config import MethodConfig
from .backends import Backend
from .gradient import _converged_mf, _to_numpy

_ANGSTROM_PER_BOHR = 0.52917721   # Å/Bohr; Ha/Bohr^2 ÷ (Å/Bohr)^2 = Ha/Å^2


class AnalyticHessianUnreliable(RuntimeError):
    """The backend returned a Hessian that fails an exact structural identity, so it must not be
    used for certification. Callers fall back to finite differences."""


def _translation_sum_rule_violation(H: np.ndarray, n: int) -> float:
    """max |H @ t| over the three uniform translations. EXACTLY zero for a correct Cartesian
    Hessian (the potential is translation-invariant), so any nonzero value is missing physics —
    not noise."""
    worst = 0.0
    for ax in range(3):
        t = np.zeros(3 * n)
        t[ax::3] = 1.0
        worst = max(worst, float(np.abs(H @ t).max()))
    return worst


def hessian_matrix(species: Species, cfg: MethodConfig, backend: Backend, *,
                   sum_rule_tol: float = 1e-4) -> np.ndarray:
    """Analytic Cartesian Hessian, (3n, 3n) in Ha/Ångström^2, from ONE converged solve.

    pyscf/gpu4pyscf return the Hessian as (natm, natm, 3, 3) = d^2E / dR_i dR_j in Ha/Bohr^2. It is
    reshaped to (3n, 3n) with the same coordinate ordering the gradient path uses (atom-major, then
    xyz) and unit-converted. Symmetrized against backend round-off, exactly like the finite-difference
    path, so the two are drop-in interchangeable.
    """
    mf = _converged_mf(species, cfg, backend)
    hobj = mf.Hessian()
    # GRID RESPONSE IS MANDATORY HERE (2026-07-30, M25). A DFT Hessian assembled on a grid that is
    # held fixed while the nuclei move is the derivative of a quantity that is not
    # translation-invariant, so it violates H @ t = 0 by the quadrature error -- 1.3e-3 Ha/Bohr^2 on
    # water at the default grid level 3, and 0.29 Ha/Ang^2 on our 26-atom reaction-4 TS, which is
    # what produced 16 spurious negative modes against a finite-difference count of 1. gpu4pyscf
    # implements the response term but defaults the flag to False (gpu4pyscf/hessian/rks.py). With it
    # on, the same geometry gives sum rule 3.5e-7 Ha/Ang^2 and n_negative = 1 in 169 s, against
    # ~16 min for the 156-gradient finite-difference Hessian. Hartree-Fock has no grid and no such
    # attribute, hence the hasattr.
    if hasattr(hobj, "grid_response"):
        hobj.grid_response = True
    h = _to_numpy(hobj.kernel())                       # (natm, natm, 3, 3), Ha/Bohr^2 (may be CuPy)
    n = species.n_atom
    if h.shape != (n, n, 3, 3):
        raise RuntimeError(f"unexpected Hessian shape {h.shape}, expected {(n, n, 3, 3)}")
    # [i, j, a, b] -> matrix[3i+a, 3j+b]: transpose to (i, a, j, b) then flatten the two pairs.
    # (Ordering verified: this convention gives |H - H^T| ~ 2e-11; the alternative gives ~2.)
    H = h.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    H = H / (_ANGSTROM_PER_BOHR ** 2)                  # Ha/Bohr^2 -> Ha/Å^2
    H = 0.5 * (H + H.T)

    # GROUNDED GUARD (2026-07-21, kept after M25 fixed the cause). The identity is exact, costs one
    # matrix-vector product, and is the only thing standing between a silently wrong Hessian and a
    # certification: the failure mode it caught (16 negative eigenvalues instead of 1) was invisible
    # in every other diagnostic. It now passes at 3.5e-7 Ha/Ang^2 with grid response on, so it is a
    # tripwire rather than a gate — but a backend regression, an unsupported grid_response path, or a
    # too-coarse grid would all show up here first, and the fallback to finite differences is correct
    # in all three cases.
    viol = _translation_sum_rule_violation(H, n)
    if viol > sum_rule_tol:
        raise AnalyticHessianUnreliable(
            f"analytic Hessian violates translational invariance by {viol:.3e} Ha/Ang^2 "
            f"(tolerance {sum_rule_tol:.1e}); backend is missing a contribution — refusing to "
            f"certify with it")
    return H
