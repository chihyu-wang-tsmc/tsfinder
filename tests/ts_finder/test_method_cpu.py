import math, pytest
from ts_finder.io.fixtures import ch4_ch3s, sih4
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig, RobustnessConfig
from ts_finder.method.backends import get_backend
from ts_finder.method.scf import run_scf

# cheap CI config: small basis + light functional, RI on (matches production RI-default).
CI = MethodConfig(functional="pbe", basis="sto-3g", df=True)

def test_fixture_converges_uks_mult2_ri():
    res = run_scf(ch4_ch3s(), CI, get_backend("cpu"))
    assert res.converged
    assert res.engine == "cpu" and res.n_bf > 0
    assert math.isfinite(res.energy)
    # doublet UKS: <S^2> near 0.75 (S=1/2). Loose bound — small basis/contamination.
    assert 0.6 < res.s_squared < 1.3

def test_inv1_guard_refuses_rks_for_open_shell():
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True, uks=False)
    with pytest.raises(ValueError):
        run_scf(ch4_ch3s(), cfg, get_backend("cpu"))     # mult=2 + uks=False -> INV-1

def test_si_molecule_converges():
    res = run_scf(sih4(), CI, get_backend("cpu"))
    assert res.converged and math.isfinite(res.energy)

def test_nonconvergence_is_flagged_not_masked():
    # force impossible convergence: 1 cycle, no escalation help
    hard = MethodConfig(functional="pbe", basis="sto-3g", df=True,
                        robustness=RobustnessConfig(max_cycle=1, try_project=False))
    res = run_scf(ch4_ch3s(), hard, get_backend("cpu"))
    assert res.converged is False           # honest flag, no exception, no fake "converged"
    assert math.isfinite(res.energy)        # returns the (unconverged) number, labeled
    assert len(res.escalations) >= 1
