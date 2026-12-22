"""Real per-atom L3 electronic features (spin population, FOD, fractional-occupation deviation).

Per-atom invariant scalars (rotation/permutation invariant) -> model node features that preserve
equivariance. Two SCFs: an unsmeared ground state for spin (smearing washes out open-shell spin,
so it must be unsmeared), and a finite-T Fermi-smeared calc for FOD/occ-deviation (ground-state
RKS occupations are 2/0 -> no closed-shell signal). Per-atom Mulliken decomposition is an
approximation; smeared FOD over-reads on open-shell frontier orbitals (conservative/high-recall).
Columns: (fod, s_squared, no_occ_dev), matching the ElectronicFeatures schema. Signals are
strong-correlation SYMPTOMS, not ground truth.
"""
from __future__ import annotations
import numpy as np

FOD_TEMPERATURE_K = 5000                 # nominal electronic temperature for the Fermi smearing
_KB_HA_PER_K = 3.166811563e-6            # Boltzmann constant, Hartree/Kelvin
_SIGMA_HARTREE = FOD_TEMPERATURE_K * _KB_HA_PER_K   # sigma derived from T so the two cannot disagree


def fod_temperature_K(sigma: float = _SIGMA_HARTREE) -> float:
    """Electronic temperature (K) corresponding to a Fermi-smearing sigma (Hartree)."""
    return sigma / _KB_HA_PER_K


def _atom_owner(mol):
    owner = np.empty(mol.nao_nr(), dtype=int)
    for iat, sl in enumerate(mol.aoslice_by_atom()):
        owner[sl[2]:sl[3]] = iat
    return owner


def _spin_orbitals_smeared(mf):
    """Yield (occ in [0,1], coeff_vec) per spin-orbital for the smeared calc."""
    occ, coeff = mf.mo_occ, mf.mo_coeff
    if np.ndim(occ) == 2:                          # UKS: (2, nmo)
        for sp in (0, 1):
            for i in range(len(occ[sp])):
                yield float(occ[sp][i]), coeff[sp][:, i]
    else:                                          # RKS: mo_occ in [0,2] -> two spin-orbitals
        for i in range(len(occ)):
            f = float(occ[i]) / 2.0
            yield f, coeff[:, i]
            yield f, coeff[:, i]


def compute_l3(species, cfg, backend, sigma: float = _SIGMA_HARTREE) -> np.ndarray:
    if not (hasattr(backend, "smeared_mf") and hasattr(backend, "converged_mf")):
        raise NotImplementedError("compute_l3 needs converged_mf + smeared_mf (CPU only in M1)")
    n = len(species.atoms)

    # --- FOD + fractional-occupation deviation from the finite-T calc ---
    mf = backend.smeared_mf(species, cfg, sigma=sigma)
    mol = mf.mol
    owner = _atom_owner(mol)
    s = mf.get_ovlp()
    fod = np.zeros(n); no_occ_dev = np.zeros(n)
    for occ, c in _spin_orbitals_smeared(mf):
        q = (s @ c) * c
        atom_q = np.array([q[owner == iat].sum() for iat in range(n)])
        fod += min(occ, 1.0 - occ) * atom_q
        no_occ_dev += occ * (1.0 - occ) * atom_q

    # --- per-atom spin population from the UNSMEARED ground state (open-shell only) ---
    spin = np.zeros(n)
    if species.mult > 1:
        gmf = backend.converged_mf(species, cfg)
        gs = gmf.get_ovlp(); gowner = _atom_owner(gmf.mol)
        dm = gmf.make_rdm1()
        if np.ndim(dm) == 3:
            ao_spin = np.einsum("ij,ji->i", dm[0] - dm[1], gs)
            spin = np.array([abs(ao_spin[gowner == iat].sum()) for iat in range(n)])

    return np.stack([fod, spin, no_occ_dev], axis=1)
