"""SCF backends. CPU backend runs real PySCF (UKS/RKS + optional RI density-fit)."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from ..io.species import Species, requires_uks
from .config import MethodConfig
from .robustness import Strategy, build_ladder


@dataclass(frozen=True)
class ScfResult:
    energy: float
    converged: bool
    n_iter: int
    s_squared: float
    homo_lumo_gap: float
    n_bf: int
    strategy: str
    escalations: tuple[str, ...]
    engine: str


def _homo_lumo_gap(mf) -> float:
    import numpy as np
    mo_e, mo_occ = mf.mo_energy, mf.mo_occ
    if getattr(mo_e, "ndim", 1) == 2:      # UKS: (2, nmo)
        occ = np.concatenate([mo_e[s][mo_occ[s] > 0] for s in (0, 1)])
        vir = np.concatenate([mo_e[s][mo_occ[s] == 0] for s in (0, 1)])
    else:
        occ = mo_e[mo_occ > 0]; vir = mo_e[mo_occ == 0]
    if len(occ) == 0 or len(vir) == 0:
        return 0.0
    return float(vir.min() - occ.max())


class Backend(ABC):
    name: str
    @abstractmethod
    def attempt_scf(self, species: Species, cfg: MethodConfig, strategy: Strategy) -> ScfResult: ...
    @abstractmethod
    def versions(self) -> dict: ...


class CPUBackend(Backend):
    name = "cpu"

    def _build(self, species, cfg):
        from pyscf import gto
        return gto.M(atom=species.pyscf_atom(), basis=cfg.basis,
                     charge=species.charge, spin=species.spin, verbose=0)

    def _attempt_mf(self, species, cfg, strategy, dm0=None):
        from pyscf import dft
        mol = self._build(species, cfg)
        uks = cfg.uks if cfg.uks is not None else requires_uks(species.mult)
        mf = dft.UKS(mol) if uks else dft.RKS(mol)
        mf.xc = cfg.functional
        if cfg.df:
            mf = mf.density_fit(auxbasis=cfg.aux_basis)
        if cfg.disp:
            mf.disp = cfg.disp        # e.g. "d3bj"; a post-SCF energy+gradient correction
        mf.max_cycle = cfg.robustness.max_cycle
        mf.level_shift = strategy.level_shift
        mf.damp = strategy.damp
        try:
            mf.init_guess = strategy.init_guess
        except Exception:
            mf.init_guess = "minao"
        if strategy.soscf:
            # Second-order SCF for oscillating/near-degenerate cases. The converged solution may be
            # non-aufbau (HOMO>LUMO) — do NOT relay its dm into a plain SCF (aufbau reoccupation
            # would flip it back into oscillation); the SOSCF mf itself supports e_tot/converged/
            # spin_square/nuc_grad_method directly (grounded), so it flows through unchanged.
            mf = mf.newton()
        if dm0 is not None:
            # WARM START (M24): used only for finite-difference displacements (±0.01 A), where the
            # electronic state is unchanged. Guard: a warm start that fails to converge falls back
            # to the cold path below rather than poisoning the ladder (M17: dm warm-starts can
            # misconverge near degeneracies; FD displacements are far from that regime, but the
            # fallback costs nothing when unused).
            mf.kernel(dm0=dm0)
            if not mf.converged:
                mf.kernel()
        else:
            mf.kernel()
        if strategy.stability and not mf.converged:
            try:
                new_mo = mf.stability()[0]
                dm = mf.make_rdm1(new_mo, mf.mo_occ)
                mf.kernel(dm)
            except Exception:
                pass
        return mf

    def attempt_scf(self, species, cfg, strategy):
        mf = self._attempt_mf(species, cfg, strategy)
        mol = mf.mol
        uks = cfg.uks if cfg.uks is not None else requires_uks(species.mult)
        s2 = float(mf.spin_square()[0]) if uks else 0.0
        return ScfResult(
            energy=float(mf.e_tot), converged=bool(mf.converged),
            n_iter=int(getattr(mf, "cycles", getattr(mf, "niter", 0)) or 0),
            s_squared=s2, homo_lumo_gap=_homo_lumo_gap(mf), n_bf=int(mol.nao_nr()),
            strategy=strategy.name, escalations=(), engine=self.name,
        )

    def converged_mf(self, species, cfg):
        """First converged unsmeared mf from the robustness ladder (same solution as run_scf)."""
        if species.mult > 1 and cfg.uks is False:
            raise ValueError("INV-1: open-shell (mult>1) requires UKS, not RKS/RHF")
        for strat in build_ladder(cfg.robustness):
            mf = self._attempt_mf(species, cfg, strat)
            if mf.converged:
                return mf
        raise RuntimeError("converged_mf: SCF did not converge across the robustness ladder")

    def smeared_mf(self, species, cfg, sigma: float = 0.0158):
        """Finite-temperature (Fermi-smeared, ~5000 K) SCF -> fractional occupations for FOD.

        A DISTINCT diagnostic calc from the labeled energy; smearing makes occupations fractional
        near degeneracies, where static correlation lives. Raises if the smeared SCF fails.
        """
        if species.mult > 1 and cfg.uks is False:
            raise ValueError("INV-1: open-shell (mult>1) requires UKS, not RKS/RHF")
        from pyscf import dft
        from pyscf.scf.addons import smearing_
        mol = self._build(species, cfg)
        uks = cfg.uks if cfg.uks is not None else requires_uks(species.mult)
        mf = dft.UKS(mol) if uks else dft.RKS(mol)
        mf.xc = cfg.functional
        if cfg.df:
            mf = mf.density_fit(auxbasis=cfg.aux_basis)
        mf.max_cycle = cfg.robustness.max_cycle
        mf = smearing_(mf, sigma=sigma, method="fermi")
        mf.kernel()
        if not mf.converged:
            raise RuntimeError("smeared_mf: finite-T SCF did not converge")
        return mf

    def versions(self):
        import pyscf
        return {"engine": "cpu", "pyscf": pyscf.__version__}


def get_backend(name: str) -> Backend:
    if name == "cpu":
        return CPUBackend()
    if name == "gpu":
        from .backends_gpu import GPUBackend
        return GPUBackend()
    raise ValueError(f"unknown backend: {name}")
