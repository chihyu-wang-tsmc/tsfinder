"""Label a geometry: cheap DFT (via ts_finder engine) or MR (CASSCF/NEVPT2, active space recorded)."""
from __future__ import annotations
import numpy as np
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig
from ts_finder.method.scf import run_scf
from ts_finder.method.gradient import compute_gradient
from ..model.element_features import element_descriptor
from .record import Record
from .electronic import compute_l3, FOD_TEMPERATURE_K


def _element_desc(species) -> np.ndarray:
    return np.array([element_descriptor(a[0]) for a in species.atoms])


def dft_label(species: Species, cfg: MethodConfig, backend, origin: str, tags=()) -> Record:
    res = run_scf(species, cfg, backend)
    if not res.converged:
        raise RuntimeError("dft_label: SCF did not converge")
    grad = compute_gradient(species, cfg, backend)
    l3 = compute_l3(species, cfg, backend)
    # Provenance: the L3 FOD column is computed at a finite electronic temperature; record it so a
    # consumer can never confuse FODs taken at different smearing temperatures.
    prov = tuple(tags) + (f"fodT{int(FOD_TEMPERATURE_K)}K",)
    return Record(atoms=species.atoms, element_desc=_element_desc(species),
                  electronic_feat=l3,
                  energy=res.energy, forces=-np.asarray(grad), curvature=None,
                  level=f"{cfg.functional}/{cfg.basis}", origin=origin, tags=prov,
                  active_space=None)


def _assert_cas_spin(cas_s2: float, mult: int, tol: float = 0.1) -> None:
    """Guard: the converged CAS ⟨S²⟩ must match the target multiplicity's ideal S(S+1).

    A wrong-spin active space yields a wrong-but-plausible MR energy (the cardinal sin). Verified
    that CASSCF splits AVAS's scalar electron count by mol.spin correctly (e.g. CH₃• → CAS ⟨S²⟩
    0.75), so this normally passes; it exists to REFUSE the rare case where it does not.
    """
    s = (mult - 1) / 2.0
    ideal = s * (s + 1.0)
    if abs(cas_s2 - ideal) > tol:
        raise RuntimeError(
            f"mr_label: CAS spin contamination (<S^2>={cas_s2:.3f}, expected {ideal:.3f}) "
            "— the active space has wrong spin character")


def mr_label(species: Species, active_space, functional_basis: str, backend, tags=(),
             ao_labels=None) -> Record:
    if active_space is None and ao_labels is None:
        raise ValueError("mr_label: MR requires active_space=(n_elec, n_orb) or ao_labels for AVAS")
    from pyscf import gto, scf, mcscf, mrpt
    mol = gto.M(atom=species.pyscf_atom(), basis=functional_basis,
                charge=species.charge, spin=species.spin, verbose=0)
    mf = (scf.UHF(mol) if species.mult > 1 else scf.RHF(mol)).run()
    if not mf.converged:
        raise RuntimeError("mr_label: HF reference did not converge")
    margin_tag = ()
    if active_space is None:
        # Open-shell AVAS auto-select is gated (not silently emitted): verified that AVAS yields a
        # SPIN-CORRECT space (CASSCF splits the scalar nelecas by mol.spin — CH₃• → CAS ⟨S²⟩ 0.75),
        # so the earlier wrong-spin fear does not materialize. The real blocker is that AVAS's default
        # radical space (e.g. "C 2p" → (5e,3o)) is poorly conditioned and radical CASSCF convergence
        # is fragile — the right ao_labels + convergence setup is a chemistry choice. Until then refuse
        # auto-select for open shell; an explicit active_space=(n_elec,n_orb) still works for radicals.
        if species.mult > 1:
            raise NotImplementedError(
                "mr_label: AVAS auto-select for open-shell (mult>1) is gated on radical CASSCF "
                "convergence/active-space tuning; pass an explicit active_space=(n_elec, n_orb)")
        from ..mr.active_space import select_active_space
        sp = select_active_space(mf, ao_labels)
        n_elec, n_orb = sp.n_elec, sp.n_orb
        margin_tag = (f"avas_margin={sp.boundary_margin:.3f}",)
    else:
        n_elec, n_orb = active_space
    cas = mcscf.CASSCF(mf, n_orb, n_elec).run()
    if not cas.converged:
        raise RuntimeError("mr_label: CASSCF did not converge")
    _assert_cas_spin(float(cas.fcisolver.spin_square(cas.ci, n_orb, cas.nelecas)[0]), species.mult)
    e_nevpt2 = mrpt.NEVPT(cas).kernel()
    energy = float(cas.e_tot + e_nevpt2)
    return Record(atoms=species.atoms, element_desc=_element_desc(species),
                  electronic_feat=np.zeros((species.n_atom, 3)), energy=energy,
                  forces=np.zeros((species.n_atom, 3)), curvature=None,
                  level=f"NEVPT2({n_elec},{n_orb})/{functional_basis}", origin="mr_reference",
                  tags=tuple(tags) + margin_tag, active_space=(n_elec, n_orb))
