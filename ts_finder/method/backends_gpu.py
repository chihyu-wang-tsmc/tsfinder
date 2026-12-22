# ts_finder/method/backends_gpu.py
from __future__ import annotations
from ..io.species import requires_uks
from .backends import Backend, ScfResult, _homo_lumo_gap


class GPUBackend(Backend):
    name = "gpu"

    def _build(self, species, cfg):
        from pyscf import gto
        return gto.M(atom=species.pyscf_atom(), basis=cfg.basis,
                     charge=species.charge, spin=species.spin, verbose=0)

    def _attempt_mf(self, species, cfg, strategy, dm0=None):
        """Build and run one ladder-rung SCF; returns the live mf, or None when the rung cannot run
        on this backend (soscf without newton support) — the caller treats None as an honest
        non-converged rung. Same CONTRACT as the CPU backend's _attempt_mf (so
        gradient._converged_mf works on both); the body differs where gpu4pyscf requires it
        (sap/vsap init-guess fallback, newton-availability guard, newton wrapped before the
        max_cycle/shift/damp settings — functionally inert since the wrapper delegates them)."""
        from gpu4pyscf import dft
        mol = self._build(species, cfg)
        uks = cfg.uks if cfg.uks is not None else requires_uks(species.mult)
        mf = dft.UKS(mol) if uks else dft.RKS(mol)
        mf.xc = cfg.functional
        if cfg.df:
            mf = mf.density_fit(auxbasis=cfg.aux_basis)
        if cfg.disp:
            mf.disp = cfg.disp        # e.g. "d3bj"; grounded working on gpu4pyscf
        if strategy.soscf and not hasattr(mf, "newton"):
            # Version safety net. Grounded: gpu4pyscf 1.7.4 DOES have newton() on the instantiated
            # (dynamically-composed) DF wrapper — class-level hasattr says False, instance works —
            # so this branch is normally dead. If a future gpu4pyscf drops it: the soscf rung's
            # other params equal the "default" rung's, so running plain would just repeat that
            # rung's exact failure — signal "rung unavailable" instead of burning a max_cycle walk.
            return None
        if strategy.soscf:
            mf = mf.newton()
        mf.max_cycle = cfg.robustness.max_cycle
        mf.level_shift = strategy.level_shift
        mf.damp = strategy.damp
        guess = strategy.init_guess
        # gpu4pyscf (as of 1.7.4) has no init_guess_by_sap, and its "vsap"
        # inherits from pyscf but needs get_vsap(), which the density-fit
        # (DFUKS/DFRKS) wrapper doesn't implement either. Fall back to "minao"
        # (always present) so the CPU-tuned ladder still runs on GPU+RI.
        if guess == "sap" and not hasattr(mf, "init_guess_by_sap"):
            guess = "vsap" if hasattr(mf, "get_vsap") else "minao"
        try:
            mf.init_guess = guess
        except Exception:
            mf.init_guess = "minao"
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
        if mf is None:
            # rung unavailable on this backend: honestly-unconverged, no SCF walk burned
            mol = self._build(species, cfg)
            return ScfResult(
                energy=float("nan"), converged=False, n_iter=0, s_squared=0.0,
                homo_lumo_gap=float("nan"), n_bf=int(mol.nao_nr()),
                strategy=strategy.name, escalations=(), engine=self.name,
            )
        mol = mf.mol
        uks = cfg.uks if cfg.uks is not None else requires_uks(species.mult)
        s2 = float(mf.spin_square()[0]) if uks else 0.0
        return ScfResult(
            energy=float(mf.e_tot), converged=bool(mf.converged),
            n_iter=int(getattr(mf, "cycles", getattr(mf, "niter", 0)) or 0),
            s_squared=s2, homo_lumo_gap=_homo_lumo_gap(mf), n_bf=int(mol.nao_nr()),
            strategy=strategy.name, escalations=(), engine=self.name,
        )

    def versions(self):
        import pyscf, gpu4pyscf
        return {"engine": "gpu", "pyscf": pyscf.__version__, "gpu4pyscf": gpu4pyscf.__version__}
