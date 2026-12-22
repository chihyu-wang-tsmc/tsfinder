"""Nuclear gradient (and energy) of the converged UKS/RKS+RI state."""
from __future__ import annotations
import numpy as np
from ..io.species import Species
from .config import MethodConfig
from .backends import Backend
from .robustness import build_ladder


def _converged_mf(species: Species, cfg: MethodConfig, backend: Backend, dm0=None):
    """Walk the robustness ladder; return the first converged mf. Raise if none converge.

    Keeping the live mf from whichever rung converges first means its convergence check and any
    property computed from it (energy, gradient) come from one single solve.
    """
    # INV-1: open-shell must be UKS (same guard run_scf enforces).
    if species.mult > 1 and cfg.uks is False:
        raise ValueError("INV-1: open-shell (mult>1) requires UKS, not RKS/RHF")
    ladder = build_ladder(cfg.robustness)
    converged_mf = None
    last_mf = None
    for strategy in ladder:
        mf = backend._attempt_mf(species, cfg, strategy, dm0=dm0)
        if mf is None:                 # rung unavailable on this backend (e.g. no newton): not
            continue                   # converged, not masked — just walk on
        last_mf = mf
        if mf.converged:
            converged_mf = mf
            break
    mf = converged_mf if converged_mf is not None else last_mf
    if mf is None or not mf.converged:
        raise RuntimeError("SCF did not converge (robustness ladder exhausted)")
    return mf


def _to_numpy(g) -> np.ndarray:
    """gpu4pyscf returns CuPy arrays; np.asarray cannot convert them implicitly."""
    return np.asarray(g.get() if hasattr(g, "get") else g)


def compute_gradient(species: Species, cfg: MethodConfig, backend: Backend) -> np.ndarray:
    mf = _converged_mf(species, cfg, backend)
    g = mf.nuc_grad_method().kernel()
    return _to_numpy(g).reshape(species.n_atom, 3)


def energy_and_gradient(species: Species, cfg: MethodConfig,
                        backend: Backend, *, dm0=None,
                        return_dm: bool = False):
    """Energy (Ha) and nuclear gradient (n,3, Ha/Bohr) from ONE converged solve.

    `dm0` warm-starts the SCF (M24; used for finite-difference displacements). `return_dm=True`
    additionally returns the converged density matrix so ONE cold solve can warm all its
    neighbours."""
    mf = _converged_mf(species, cfg, backend, dm0=dm0)
    g = mf.nuc_grad_method().kernel()
    out = (float(mf.e_tot), _to_numpy(g).reshape(species.n_atom, 3))
    if return_dm:
        return out + (_to_numpy(mf.make_rdm1()),)
    return out
