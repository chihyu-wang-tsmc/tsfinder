import numpy as np
import pytest
from atomistic_foundation.saddle.refine import refine_saddle, RefineResult


class _DiatomicR:
    """Two 'atoms', V = f(r) with r=|p1-p0|; analytic gradient. Linear -> rank-5 trans/rot."""

    def __init__(self, f, df):
        self.f, self.df = f, df

    def energy(self, x):
        p = np.asarray(x, float).reshape(2, 3)
        return float(self.f(np.linalg.norm(p[1] - p[0])))

    def gradient(self, x):
        p = np.asarray(x, float).reshape(2, 3)
        d = p[1] - p[0]
        r = np.linalg.norm(d)
        g1 = self.df(r) * d / r
        return np.concatenate([-g1, g1])


def _antiwell():
    # saddle at r=1 (max along r): V = -(r-1)^2
    return _DiatomicR(lambda r: -(r - 1.0) ** 2, lambda r: -2.0 * (r - 1.0))


def _double_barrier():
    # V = (r-1)^2 (r-3)^2: minima r=1,3; saddle r=2. Curvature POSITIVE near r=1.4.
    return _DiatomicR(lambda r: (r - 1.0) ** 2 * (r - 3.0) ** 2,
                      lambda r: 2 * (r - 1.0) * (r - 3.0) ** 2 + 2 * (r - 1.0) ** 2 * (r - 3.0))


def _x_at(r):
    return np.array([0.0, 0.0, 0.0, r, 0.0, 0.0])


def _r_of(x):
    p = x.reshape(2, 3)
    return float(np.linalg.norm(p[1] - p[0]))


def test_converges_to_known_saddle():
    res = refine_saddle(_antiwell(), _x_at(1.3), fmax_tol=1e-4)
    assert isinstance(res, RefineResult)
    assert res.converged is True
    assert res.fmax < 1e-4
    assert abs(_r_of(res.x) - 1.0) < 1e-3            # the saddle
    assert abs(res.energy) < 1e-6                    # V(saddle) = 0


def test_no_negative_mode_start_walks_uphill_to_saddle():
    # r=1.4 has POSITIVE curvature: the forced-uphill branch must engage, walk toward r=2 where
    # curvature turns negative, then natural Newton converges to the saddle at r=2.
    res = refine_saddle(_double_barrier(), _x_at(1.4), fmax_tol=1e-4, max_steps=50)
    assert res.converged is True
    assert abs(_r_of(res.x) - 2.0) < 1e-3


def test_trust_radius_caps_the_step():
    res = refine_saddle(_antiwell(), _x_at(2.5), fmax_tol=1e-6, max_steps=1, trust=0.1)
    assert np.linalg.norm(res.x - _x_at(2.5)) <= 0.1 + 1e-9
    assert res.steps == 1


def test_honest_nonconvergence_reports_final_geometry():
    res = refine_saddle(_antiwell(), _x_at(2.5), fmax_tol=1e-6, max_steps=1, trust=0.1)
    assert res.converged is False
    # fmax must describe the RETURNED x, not the start
    g = _antiwell().gradient(res.x)
    fmax_at_x = float(np.max(np.linalg.norm((-g).reshape(-1, 3), axis=1)))
    assert res.fmax == pytest.approx(fmax_at_x, rel=1e-12)


def test_rejects_bad_shape():
    with pytest.raises(ValueError):
        refine_saddle(_antiwell(), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        refine_saddle(_antiwell(), np.zeros(7))


# Grounded SiHCl3 regression: linear-path top (t=0.583) between the def2-svp relaxed endpoints.
_SIHCL3_START = np.array([ 0.00317247,  0.00317247,  0.03534939,  0.30338016,  0.30338016,
                           2.23990830, -1.07331820, -1.07331820,  2.46720191, -1.18629809,
                           1.18480512, -1.19374379,  1.18480512, -1.18629809, -1.19374379])


@pytest.mark.slow
def test_dft_refines_sihcl3_to_verified_ts():
    # The grounded run: 4 steps from here to fmax 0.0142 with exactly one negative mode (-0.225).
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.verify import classify_stationary_point

    cfg = MethodConfig(functional="pbe", basis="def2-svp", df=True)
    pes = CachedDFTPES(("Si", "H", "Cl", "Cl", "Cl"), cfg, get_backend("cpu"), max_cache=4096)
    res = refine_saddle(pes, _SIHCL3_START, fmax_tol=0.02, max_steps=8)
    assert res.converged is True
    assert res.steps <= 8
    sp = classify_stationary_point(pes, res.x)
    assert sp.is_stationary and sp.n_negative == 1   # a certified first-order saddle
    assert sp.vib_eigenvalues[0] < -0.1              # grounded: -0.225


# --- M21: Bofill quasi-Newton Hessian updates -------------------------------------------------
# The refiner's cost IS the finite-difference Hessian (2*3n gradients per step). These pin that the
# update reaches the same saddle while actually building fewer of them, and that the guards which
# make that safe really fire.
from atomistic_foundation.saddle.refine import _bofill_update    # noqa: E402


def test_bofill_satisfies_the_secant_condition():
    # Pure algebra, no refiner loop: after one update H must map dx onto dg exactly.
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6))
    H = 0.5 * (A + A.T)                       # symmetric, indefinite — a saddle-like Hessian
    dx = rng.normal(size=6)
    dg = rng.normal(size=6)
    H_new = _bofill_update(H, dx, dg)
    assert np.allclose(H_new, H_new.T, atol=1e-12)          # stays symmetric
    assert np.allclose(H_new @ dx, dg, atol=1e-8)           # secant condition


def test_bofill_degenerate_step_is_a_noop():
    H = np.eye(4)
    z = np.zeros(4)
    assert np.array_equal(_bofill_update(H, z, z), H)       # no nan, no change
    assert np.all(np.isfinite(_bofill_update(H, z, np.ones(4))))


def test_update_reaches_the_same_saddle_with_fewer_hessians():
    exact = refine_saddle(_double_barrier(), _x_at(1.4), fmax_tol=1e-4)
    upd = refine_saddle(_double_barrier(), _x_at(1.4), fmax_tol=1e-4, hessian_recompute=5)
    assert upd.converged is True
    assert _r_of(upd.x) == pytest.approx(2.0, abs=1e-3)     # same saddle as the exact path
    assert _r_of(exact.x) == pytest.approx(2.0, abs=1e-3)
    # the POINT of the feature: it must actually skip Hessians, not just agree. Strict form —
    # within one recompute period only the initial Hessian is exact. An earlier version of this
    # assertion was the loose `< steps`, which silently tolerated a guard that was discarding
    # CORRECT updates whenever the walk first entered negative curvature.
    assert upd.steps <= 5
    assert upd.exact_hessians == 1
    assert exact.exact_hessians == exact.steps              # default path unchanged


def test_default_builds_one_hessian_per_step():
    res = refine_saddle(_antiwell(), _x_at(1.3), fmax_tol=1e-4)
    assert res.exact_hessians == res.steps


def test_guard_recovers_when_the_update_is_garbage(monkeypatch):
    # Corrupt the update so it returns a positive-definite matrix — destroying the negative mode
    # that mode-following depends on. The run must still land on the saddle, by falling back to
    # exact Hessians (and must SAY so via exact_hessians rather than hiding the degradation).
    # NOT the anti-well: it is exactly quadratic, so the first exact-Hessian Newton step lands on
    # the saddle and no update is ever taken. The double barrier needs several steps, so the
    # corrupted update actually gets used and the guard has something to catch.
    import atomistic_foundation.saddle.refine as R
    monkeypatch.setattr(R, "_bofill_update", lambda H, dx, dg: np.eye(H.shape[0]))
    res = R.refine_saddle(_double_barrier(), _x_at(1.4), fmax_tol=1e-4, hessian_recompute=5)
    assert res.converged is True
    assert _r_of(res.x) == pytest.approx(2.0, abs=1e-3)
    assert res.exact_hessians > 1


def test_negative_mode_discovery_does_not_trigger_a_recompute():
    # Regression for a real design error: the first guard counted negative modes, so it fired when
    # the walk legitimately entered the barrier (0 negative modes -> 1) and threw away a CORRECT
    # update. Discovering the negative mode is the POINT of the forced-uphill branch, so this start
    # (r=1.4, positive curvature) must cost exactly one Hessian.
    res = refine_saddle(_double_barrier(), _x_at(1.4), fmax_tol=1e-4, hessian_recompute=5)
    assert res.converged is True
    assert _r_of(res.x) == pytest.approx(2.0, abs=1e-3)
    assert res.exact_hessians == 1


def test_fmax_backout_guard_fires_on_its_own(monkeypatch):
    # Isolates the SECOND guard. A hugely over-scaled Hessian keeps the eigenvectors (so the
    # mode-overlap guard stays silent) but produces a bad step. Distinct from the garbage-update
    # test, where the n_neg/overlap guard could have accounted for the recompute by itself.
    import atomistic_foundation.saddle.refine as R
    monkeypatch.setattr(R, "_bofill_update", lambda H, dx, dg: -8.0 * H)
    res = R.refine_saddle(_double_barrier(), _x_at(1.4), fmax_tol=1e-4, hessian_recompute=5,
                          mode_overlap_tol=0.0)          # overlap guard disabled: fmax guard only
    assert res.exact_hessians > 1
    assert res.fmax < 1e-4 or res.converged is False      # never a false convergence claim


def test_rejects_bad_hessian_recompute():
    with pytest.raises(ValueError):
        refine_saddle(_antiwell(), _x_at(1.3), hessian_recompute=0)
    with pytest.raises(ValueError):
        refine_saddle(_antiwell(), _x_at(1.3), hessian_recompute=-1)


@pytest.mark.slow
def test_dft_refines_sihcl3_with_hessian_updates():
    # End-to-end evidence for the milestone's actual claim: SAME verified TS, FEWER Hessians.
    # The fast tests run a 1-D diatomic whose projected Hessian is 1x1, so mode mixing — the thing
    # Bofill has to get right — is only exercised here.
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.verify import classify_stationary_point

    cfg = MethodConfig(functional="pbe", basis="def2-svp", df=True)
    pes = CachedDFTPES(("Si", "H", "Cl", "Cl", "Cl"), cfg, get_backend("cpu"), max_cache=4096)
    res = refine_saddle(pes, _SIHCL3_START, fmax_tol=0.02, max_steps=8, hessian_recompute=5)
    assert res.converged is True
    assert res.exact_hessians < res.steps                 # the cost claim
    sp = classify_stationary_point(pes, res.x)
    assert sp.is_stationary and sp.n_negative == 1        # the correctness claim, independently
    assert sp.vib_eigenvalues[0] < -0.1                   # grounded: -0.225


# --- M26: the refiner takes the analytic Hessian when the PES has a usable one -----------------
# Certification switched to the analytic Hessian in M25 (5x on 26 atoms once XC grid response is
# enabled). The refiner is the other consumer of exact Hessians, and it was hard-wired to finite
# differences for two reasons that no longer both apply: ML PESs have no analytic Hessian (still
# true, hence the dispatch) and the DFT one was refused by the sum-rule guard (no longer true).

class _AnalyticDiatomic(_DiatomicR):
    """_DiatomicR plus a closed-form Cartesian Hessian, and a counter so a test can prove which
    path was taken. d2V/dp1dp1 = f''(r) n n^T + f'(r) (I - n n^T)/r with n = d/r; the p0 blocks
    follow from translational invariance."""

    def __init__(self, f, df, ddf):
        super().__init__(f, df)
        self.ddf = ddf
        self.hessian_calls = 0

    def hessian(self, x):
        self.hessian_calls += 1
        p = np.asarray(x, float).reshape(2, 3)
        d = p[1] - p[0]
        r = float(np.linalg.norm(d))
        n = d / r
        nn = np.outer(n, n)
        K = self.ddf(r) * nn + self.df(r) * (np.eye(3) - nn) / r
        return np.block([[K, -K], [-K, K]])


def _analytic_antiwell():
    return _AnalyticDiatomic(lambda r: -(r - 1.0) ** 2, lambda r: -2.0 * (r - 1.0),
                             lambda r: -2.0)


def test_refiner_uses_analytic_hessian_when_available():
    pes = _analytic_antiwell()
    res = refine_saddle(pes, _x_at(1.3), fmax_tol=1e-4)
    assert res.converged is True
    assert abs(_r_of(res.x) - 1.0) < 1e-3                   # same saddle as the finite-difference run
    assert res.hessian_source == "analytic"
    assert pes.hessian_calls == res.exact_hessians          # every exact Hessian came from there


def test_analytic_and_fd_refinement_agree():
    # The verdict must not depend on where the Hessian came from.
    a = refine_saddle(_analytic_antiwell(), _x_at(1.3), fmax_tol=1e-4)
    f = refine_saddle(_antiwell(), _x_at(1.3), fmax_tol=1e-4)
    assert _r_of(a.x) == pytest.approx(_r_of(f.x), abs=1e-4)
    assert a.hessian_source == "analytic" and f.hessian_source == "finite-difference"


def test_use_analytic_false_forces_finite_difference():
    pes = _analytic_antiwell()
    res = refine_saddle(pes, _x_at(1.3), fmax_tol=1e-4, use_analytic=False)
    assert res.converged is True
    assert res.hessian_source == "finite-difference"
    assert pes.hessian_calls == 0


def test_refused_analytic_hessian_is_asked_for_exactly_once():
    # A refusal is a property of the method, not the geometry (the CPU PySCF backend refuses every
    # time). Without the latch, a multi-Hessian walk would pay for a refused analytic Hessian on
    # every exact step -- a silent slowdown on top of the finite-difference cost it still pays.
    from ts_finder.method.hessian import AnalyticHessianUnreliable

    class _Refusing(_AnalyticDiatomic):
        def hessian(self, x):
            self.hessian_calls += 1
            raise AnalyticHessianUnreliable("injected refusal")

    # the double barrier, NOT the anti-well: the anti-well is exactly quadratic, so the first
    # Newton step lands on the saddle and only one exact Hessian is ever built.
    pes = _Refusing(lambda r: (r - 1.0) ** 2 * (r - 3.0) ** 2,
                    lambda r: 2 * (r - 1.0) * (r - 3.0) ** 2 + 2 * (r - 1.0) ** 2 * (r - 3.0),
                    None)
    res = refine_saddle(pes, _x_at(1.4), fmax_tol=1e-6, max_steps=10)
    assert res.exact_hessians >= 2                           # several exact Hessians were built
    assert pes.hessian_calls == 1                            # but analytic was only tried once
    assert res.hessian_source == "finite-difference"
