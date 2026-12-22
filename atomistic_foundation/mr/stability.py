"""Rigorous (expensive) barrier-vs-active-space stability check for an MR reference.

Runs CASSCF->NEVPT2 at the base active space and at perturbed sizes; if the total energy swings
beyond tol, the reference is active-space-sensitive and must be treated as marginal. This is the
honest, costly counterpart to active_space's cheap boundary_margin. Opt-in — never per-label.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class StabilityReport:
    energies: dict            # n_orb -> total energy (CASSCF e_tot + NEVPT2 correction)
    max_swing: float
    stable: bool


def _mr_energy(mf, n_orb, n_elec):
    from pyscf import mcscf, mrpt
    cas = mcscf.CASSCF(mf, n_orb, n_elec).run()
    if not cas.converged:
        raise RuntimeError(f"stability: CASSCF({n_orb},{n_elec}) did not converge")
    return float(cas.e_tot + mrpt.NEVPT(cas).kernel())


def active_space_stability(mf, base, deltas=(1,), tol: float = 2e-3) -> StabilityReport:
    n_mo = mf.mo_coeff.shape[1]
    energies = {base.n_orb: _mr_energy(mf, base.n_orb, base.n_elec)}
    for d in deltas:
        norb = base.n_orb + d
        if 0 < norb <= n_mo and norb not in energies:
            energies[norb] = _mr_energy(mf, norb, base.n_elec)
    vals = list(energies.values())
    swing = float(max(vals) - min(vals))
    return StabilityReport(energies=energies, max_swing=swing, stable=swing < tol)
