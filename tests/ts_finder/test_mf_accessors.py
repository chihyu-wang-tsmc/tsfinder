import numpy as np, pytest
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig, RobustnessConfig
from ts_finder.method.backends import get_backend
from ts_finder.method.scf import run_scf


def _cfg():
    return MethodConfig(functional="pbe", basis="sto-3g", df=True)


def _h2(r):
    return Species(charge=0, atoms=(("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, r)), mult=1)


def _max_frac(mo_occ):
    occ = np.concatenate([np.ravel(o) for o in mo_occ]) if np.ndim(mo_occ) == 2 else np.ravel(mo_occ)
    return float(np.max(np.abs(occ - np.round(occ))))


def test_converged_mf_matches_run_scf_energy():
    be = get_backend("cpu")
    mf = be.converged_mf(_h2(0.74), _cfg())
    assert mf.converged
    assert float(mf.e_tot) == pytest.approx(run_scf(_h2(0.74), _cfg(), be).energy, abs=1e-8)


def test_converged_mf_raises_on_non_convergence():
    be = get_backend("cpu")
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True,
                       robustness=RobustnessConfig(max_cycle=0))
    with pytest.raises(RuntimeError):
        be.converged_mf(_h2(0.74), cfg)


def test_smeared_mf_gives_fractional_occupations_when_stretched():
    be = get_backend("cpu")
    eq = be.smeared_mf(_h2(0.74), _cfg())
    st = be.smeared_mf(_h2(2.4), _cfg())
    assert eq.converged and st.converged
    assert _max_frac(st.mo_occ) > _max_frac(eq.mo_occ) + 0.1   # eq ~integer, stretched ~fractional


def test_smeared_mf_keeps_inv1_guard():
    # Consistency with converged_mf/run_scf: open-shell + explicit RKS is a hard INV-1 error.
    be = get_backend("cpu")
    radical = Species(charge=0, atoms=(("H", 0.0, 0.0, 0.0),), mult=2)
    with pytest.raises(ValueError, match="INV-1"):
        be.smeared_mf(radical, MethodConfig(functional="pbe", basis="sto-3g", df=True, uks=False))
