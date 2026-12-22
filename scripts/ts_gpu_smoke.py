"""Manual GPU validation: the CH4+CH3S doublet fixture, UKS+RI, on GPU4PySCF.

Note: wb97x-d raises NotImplementedError on this box (gpu4pyscf 1.7.4's
pyscf.scf.dispersion.parse_dft has no entry for it -- the dispersion
correction package/hook isn't wired up here). Falls back to wb97x-v, which
converges cleanly under GPU UKS+RI.
"""
from ts_finder.io.fixtures import ch4_ch3s
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from ts_finder.method.scf import run_scf

if __name__ == "__main__":
    cfg = MethodConfig(functional="wb97x-v", basis="def2-tzvp", df=True)
    res = run_scf(ch4_ch3s(), cfg, get_backend("gpu"))
    print(f"engine={res.engine} converged={res.converged} E={res.energy:.6f} "
          f"<S^2>={res.s_squared:.3f} gap={res.homo_lumo_gap:.3f} "
          f"n_bf={res.n_bf} escalations={res.escalations}")
