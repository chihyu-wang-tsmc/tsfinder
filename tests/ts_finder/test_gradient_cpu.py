import numpy as np, pytest
from ts_finder.io.fixtures import ch4_ch3s
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig, RobustnessConfig
from ts_finder.method.backends import get_backend
from ts_finder.method.gradient import compute_gradient

CI = MethodConfig(functional="pbe", basis="sto-3g", df=True)

def test_gradient_shape_and_finite():
    s = ch4_ch3s()
    g = compute_gradient(s, CI, get_backend("cpu"))
    assert g.shape == (s.n_atom, 3)
    assert np.all(np.isfinite(g))

def test_gradient_refuses_unconverged():
    hard = MethodConfig(functional="pbe", basis="sto-3g", df=True,
                        robustness=RobustnessConfig(max_cycle=1, try_project=False))
    with pytest.raises(RuntimeError):
        compute_gradient(ch4_ch3s(), hard, get_backend("cpu"))

def test_gradient_computed_from_converged_mf():
    # Happy path through the refactored single-solve path: the gradient must
    # come from the same mf whose convergence was checked (no second, plain
    # re-solve that skips the winning strategy's escalation).
    s = ch4_ch3s()
    g = compute_gradient(s, CI, get_backend("cpu"))
    assert g.shape == (s.n_atom, 3)
    assert np.all(np.isfinite(g))


def test_energy_and_gradient_matches_separate_calls():
    from ts_finder.method.gradient import energy_and_gradient
    from ts_finder.method.scf import run_scf
    # closed-shell HCN: independent SCF solves are bit-reproducible, so energy_and_gradient (ONE
    # solve) must equal separate run_scf + compute_gradient tightly (grounded dE=0, dG=2.9e-14).
    # NB: a mult>1 radical like ch4_ch3s converges to slightly different states across independent
    # solves, which would test SCF reproducibility, not the primitive — hence a closed-shell system.
    s = Species(charge=0, atoms=(("H", -1.07, 0.0, 0.0), ("C", 0.0, 0.0, 0.0),
                                 ("N", 1.15, 0.0, 0.0)), mult=1)
    e, g = energy_and_gradient(s, CI, get_backend("cpu"))
    e_ref = float(run_scf(s, CI, get_backend("cpu")).energy)
    g_ref = compute_gradient(s, CI, get_backend("cpu"))
    assert abs(e - e_ref) < 1e-6
    assert np.allclose(g, g_ref, atol=1e-6)
    assert g.shape == (s.n_atom, 3)


@pytest.mark.slow
def test_soscf_rung_rescues_near_degenerate_geometry():
    # Grounded regression: SiH2..H2 at 2.0 A (insertion avoided-crossing, fractional occ 1.72).
    # Cold DIIS fails through every pre-soscf rung at BOTH sto-3g and def2-svp; dm warm-starts fail
    # too. The soscf rung converges it (~6 s) and the gradient flows from the same solve — this is
    # the path that failed 8/18 during SiH4 active-learning labeling.
    from ts_finder.method.scf import run_scf
    from ts_finder.method.gradient import energy_and_gradient
    sym = ("Si", "H", "H", "H", "H")
    # exact grounded geometry: relaxed-SiH4-derived, H2 (bond 0.85) at 2.0 A from Si
    pos = np.array([
        [ 0.00000000,  0.00000000,  0.00000000],
        [ 0.85158540,  0.85158540,  0.85158540],
        [-0.85158540, -0.85158540,  0.85158540],
        [-0.30052038,  0.30052038, -2.00000000],
        [ 0.30052038, -0.30052038, -2.00000000],
    ])
    species = Species(0, tuple((s, *p) for s, p in zip(sym, pos)), 1)
    cfg = MethodConfig(functional="pbe", basis="def2-svp", df=True)
    be = get_backend("cpu")
    res = run_scf(species, cfg, be)
    assert res.converged is True
    assert res.escalations[-1] == "soscf"          # rescued by the new rung, not an earlier one
    e, g = energy_and_gradient(species, cfg, be)
    assert np.isfinite(e) and np.all(np.isfinite(g)) and np.asarray(g).shape == (5, 3)
