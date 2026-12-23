import numpy as np
import pytest
from atomistic_foundation.saddle.verify import classify_stationary_point, StationaryPoint


class _Diatomic:
    """Two 'atoms', V = sign*(r-1)^2 with r=|p1-p0|: sign=+1 a minimum at r=1, sign=-1 a saddle.
    Linear geometry -> exercises the rank-5 trans/rot path; exactly ONE vibrational mode."""

    def __init__(self, sign):
        self.sign = float(sign)

    def energy(self, x):
        p = np.asarray(x, float).reshape(2, 3)
        r = np.linalg.norm(p[1] - p[0])
        return self.sign * (r - 1.0) ** 2

    def gradient(self, x):
        p = np.asarray(x, float).reshape(2, 3)
        d = p[1] - p[0]
        r = np.linalg.norm(d)
        g1 = self.sign * 2.0 * (r - 1.0) * d / r
        return np.concatenate([-g1, g1])


_X_EQ = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])          # r = 1 exactly


def test_minimum_classified():
    sp = classify_stationary_point(_Diatomic(+1), _X_EQ)
    assert isinstance(sp, StationaryPoint)
    assert sp.is_stationary is True
    assert sp.n_trans_rot == 5                     # linear
    assert len(sp.vib_eigenvalues) == 1
    assert sp.n_negative == 0


def test_saddle_classified_bug_b_regression():
    # THE regression: under the magnitude-slice bug the single negative eigenvalue sorts below the
    # projected-out ~0 modes and is silently dropped -> n_negative would be 0. Must be 1.
    sp = classify_stationary_point(_Diatomic(-1), _X_EQ)
    assert sp.is_stationary is True
    assert sp.n_negative == 1
    assert sp.vib_eigenvalues[0] < -0.1            # a clearly negative curvature, not noise


def test_nonstationary_reported_honestly():
    x = np.array([0.0, 0.0, 0.0, 1.3, 0.0, 0.0])   # r=1.3: not stationary on the well
    sp = classify_stationary_point(_Diatomic(+1), x)
    assert sp.is_stationary is False               # fmax honest
    assert sp.n_negative == 0                      # mode count still computed, independently


class _BentTriatomic:
    """Three 'atoms' at a bent equilibrium (atom 0 at the corner, bonds along x and y, angle 90 deg):
    V = s_bond*[(r01-1)^2 + (r02-1)^2] + (cos(theta))^2. With s_bond=-1 the two bond stretches are
    negative modes and the angle mode is positive -> a SECOND-order saddle (n_negative == 2) on a
    BENT (rank-6 trans/rot) geometry — covers both paths the diatomic tests cannot, without DFT.
    Gradient by central differences of the analytic energy (h=1e-6; the classifier's h=0.01 Hessian
    step dominates, and neg_tol guards the residual noise)."""

    def __init__(self, s_bond):
        self.s_bond = float(s_bond)

    def energy(self, x):
        p = np.asarray(x, float).reshape(3, 3)
        d1, d2 = p[1] - p[0], p[2] - p[0]
        r1, r2 = np.linalg.norm(d1), np.linalg.norm(d2)
        cos_t = float(np.dot(d1, d2) / (r1 * r2))
        return self.s_bond * ((r1 - 1.0) ** 2 + (r2 - 1.0) ** 2) + cos_t ** 2

    def gradient(self, x, h=1e-6):
        x = np.asarray(x, float)
        g = np.zeros_like(x)
        for i in range(len(x)):
            xp = x.copy(); xp[i] += h
            xm = x.copy(); xm[i] -= h
            g[i] = (self.energy(xp) - self.energy(xm)) / (2 * h)
        return g


_X_BENT = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])   # r1=r2=1, theta=90 deg


def test_bent_minimum_rank6():
    sp = classify_stationary_point(_BentTriatomic(+1), _X_BENT)
    assert sp.is_stationary is True
    assert sp.n_trans_rot == 6                     # bent -> full rank
    assert len(sp.vib_eigenvalues) == 3
    assert sp.n_negative == 0


def test_higher_order_saddle_classified():
    # two negative bond-stretch modes + one positive angle mode -> n_negative == 2 (NOT a TS)
    sp = classify_stationary_point(_BentTriatomic(-1), _X_BENT)
    assert sp.is_stationary is True
    assert sp.n_trans_rot == 6
    assert sp.n_negative == 2


def test_negative_modes_say_which_way_the_saddle_opens():
    # the count is the verdict; the direction is only reported, so it must be the SAME modes
    sp = classify_stationary_point(_Diatomic(-1), _X_EQ)
    v = sp.negative_modes[0].reshape(2, 3)
    assert sp.negative_modes.shape == (1, 6)
    assert np.allclose(abs(v[1] - v[0]), [np.sqrt(2.0), 0.0, 0.0])      # the bond stretches,
    assert np.allclose(v.sum(axis=0), 0.0)                              # nothing translates

    pes = _BentTriatomic(-1)
    sp = classify_stationary_point(pes, _X_BENT)
    assert sp.negative_modes.shape == (2, 9)
    assert np.allclose(sp.negative_modes @ sp.negative_modes.T, np.eye(2))
    for v, lam in zip(sp.negative_modes, sp.vib_eigenvalues):           # same order as the spectrum
        curvature = v @ (pes.gradient(_X_BENT + 1e-3 * v) - pes.gradient(_X_BENT - 1e-3 * v)) / 2e-3
        assert curvature == pytest.approx(lam, rel=1e-3)

    assert classify_stationary_point(_Diatomic(+1), _X_EQ).negative_modes.shape == (0, 6)


def test_rejects_bad_shape():
    with pytest.raises(ValueError):
        classify_stationary_point(_Diatomic(+1), np.zeros((2, 3)))   # not 1-D
    with pytest.raises(ValueError):
        classify_stationary_point(_Diatomic(+1), np.zeros(7))        # not a multiple of 3


def _dft_pes():
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    return CachedDFTPES(("H", "C", "N"), cfg, get_backend("cpu"), max_cache=1024)


# Geometries from the grounded first-verified-ML-TS run (docs/results/2026-07-11-first-verified-ml-ts.md).
# Relaxed with fire_minimize to fmax<0.03; the ML TS validated at DFT fmax 0.0331.
_HCN_MIN = np.array([-1.10473090e+00,  1.88850830e-18,  1.99479015e-16, -8.04609040e-03,  1.56061121e-16,
                     3.49946682e-16,  1.19278169e+00, -4.98711737e-17, -3.26773176e-16])
_HNC_MIN = np.array([ 1.93946759e+00,  6.37596081e-01, -6.34085505e-15, -1.78718501e-01, -2.03640051e-01,
                     1.53248049e-14,  9.89259476e-01,  1.66066252e-01, -1.22813960e-14])
_ML_TS = np.array([ 0.38752300, -1.16791124,  0.00000000, -0.06479302,  0.05989829,  0.00000000,
                    1.21211538, -0.09066981,  0.00000000])


@pytest.mark.slow
def test_dft_classifies_ml_ts_and_minima_controls():
    # The exact analysis that verified the first ML-found TS, with the controls that caught both
    # historical bugs. If the controls fail, the classifier is untrustworthy regardless of the TS row.
    pes = _dft_pes()
    hcn = classify_stationary_point(pes, _HCN_MIN)
    hnc = classify_stationary_point(pes, _HNC_MIN)
    ts = classify_stationary_point(pes, _ML_TS)
    # controls first: both relaxed minima must be clean
    assert hcn.is_stationary and hcn.n_negative == 0 and hcn.n_trans_rot == 5   # linear
    assert hnc.is_stationary and hnc.n_negative == 0 and hnc.n_trans_rot == 6   # bent
    # the claim under test: exactly one negative mode at the ML TS
    assert ts.is_stationary and ts.n_negative == 1 and ts.n_trans_rot == 6
    assert ts.vib_eigenvalues[0] < -0.1            # grounded: -0.4879, far above the noise floor


# --- M22: analytic Hessian path ---------------------------------------------------------------
# The classifier prefers pes.hessian(x) (analytic, one solve, no step size) over its
# finite-difference fallback. These pin the dispatch and the analytic==FD agreement at the unit
# level; the slow DFT tests ground it on the real gpu4pyscf Hessian (incl. D3 + density fitting).

class _QuadraticPES:
    """V = 0.5 x^T A x: exact gradient A x, exact Hessian A. Provides an analytic `.hessian`, so the
    classifier's analytic path carries NO discretization error and can be compared against its own
    finite-difference path with a tight tolerance."""

    def __init__(self, A):
        self.A = np.asarray(A, float)

    def energy(self, x):
        x = np.asarray(x, float)
        return 0.5 * float(x @ self.A @ x)

    def gradient(self, x):
        return self.A @ np.asarray(x, float)

    def hessian(self, x):
        return self.A


def _sym(n, seed):
    M = np.random.default_rng(seed).normal(size=(n, n))
    return 0.5 * (M + M.T)


def test_classifier_uses_analytic_hessian_when_present():
    pes = _QuadraticPES(_sym(6, 0))
    sp = classify_stationary_point(pes, np.array([0.1, -0.2, 0.3, 0.4, -0.1, 0.2]))
    assert sp.hessian_source == "analytic"


def test_analytic_and_fd_paths_agree():
    pes = _QuadraticPES(_sym(6, 1))
    x = np.array([0.2, 0.1, -0.3, 0.5, 0.0, -0.2])
    a = classify_stationary_point(pes, x, use_analytic=True)
    f = classify_stationary_point(pes, x, use_analytic=False)
    assert a.hessian_source == "analytic" and f.hessian_source == "finite-difference"
    assert a.n_negative == f.n_negative
    np.testing.assert_allclose(a.vib_eigenvalues, f.vib_eigenvalues, atol=1e-5)


def test_fallback_to_fd_when_no_hessian_method():
    # _Diatomic has no .hessian -> must fall back, and still classify the saddle correctly
    sp = classify_stationary_point(_Diatomic(-1), _X_EQ)
    assert sp.hessian_source == "finite-difference"
    assert sp.n_negative == 1


def test_use_analytic_false_forces_fd_even_with_hessian():
    pes = _QuadraticPES(_sym(6, 2))
    sp = classify_stationary_point(pes, np.array([0.1, 0.2, 0.3, -0.1, -0.2, -0.3]),
                                   use_analytic=False)
    assert sp.hessian_source == "finite-difference"


def test_sum_rule_detects_a_broken_hessian():
    # The identity the guard rests on: a correct Cartesian Hessian annihilates uniform translations.
    from ts_finder.method.hessian import _translation_sum_rule_violation
    # a translation-invariant pair potential Hessian: blocks [[K,-K],[-K,K]] -> exactly annihilates
    K = np.diag([2.0, 1.0, 0.5])
    good = np.block([[K, -K], [-K, K]])
    assert _translation_sum_rule_violation(good, 2) < 1e-12
    bad = good.copy()
    bad[0, 0] += 0.3                                   # break it by the magnitude seen on rxn 4
    assert _translation_sum_rule_violation(bad, 2) == pytest.approx(0.3, abs=1e-12)


def test_classifier_falls_back_visibly_when_analytic_is_rejected():
    # The fallback must be VISIBLE in the result and must still produce the correct verdict. Driven
    # by an injected failure rather than by a real backend, because as of M25 no supported
    # configuration produces a rejected Hessian — the behaviour still has to be pinned for the day
    # one does (backend regression, an unsupported grid_response path, a too-coarse grid).
    from ts_finder.method.hessian import AnalyticHessianUnreliable

    class _Rejecting(_Diatomic):
        def hessian(self, x):
            raise AnalyticHessianUnreliable("injected: sum rule violated by 2.9e-01 Ha/Ang^2")

    sp = classify_stationary_point(_Rejecting(-1), _X_EQ)
    assert sp.hessian_source.startswith("finite-difference (analytic rejected")
    assert "AnalyticHessianUnreliable" in sp.hessian_source
    assert sp.n_negative == 1                          # verdict still correct via finite difference


@pytest.mark.slow
def test_analytic_hessian_passes_sum_rule_water():
    # M25 (2026-07-30): with XC grid response enabled the analytic Hessian satisfies translational
    # invariance to ~1e-7 Ha/Ang^2. Before it was enabled this same call raised, because a
    # fixed-grid DFT Hessian differentiates a quantity that is not translation-invariant (water:
    # 4.6e-3 Ha/Ang^2, above the ~1e-3 resolution mode counting needs).
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from ts_finder.method.hessian import _translation_sum_rule_violation
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    pes = CachedDFTPES(("O", "H", "H"), cfg, get_backend("gpu"), max_cache=64)
    x = np.array([0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0])
    H = pes.hessian(x)                                 # must NOT raise
    assert _translation_sum_rule_violation(H, 3) < 1e-4
    sp = classify_stationary_point(pes, x)
    assert sp.hessian_source == "analytic"
    assert sp.n_negative == 0                          # water bends/stretches: all positive


@pytest.mark.slow
def test_analytic_hessian_reproduces_rxn4_certification():
    # THE regression, and the reason the sum-rule guard exists. On this 26-atom verified TS the
    # fixed-grid analytic Hessian violated the sum rule by 0.29 Ha/Ang^2 and reported 16 negative
    # modes where finite difference gives exactly 1 — silent, and wrong in the one number the
    # project never approximates. With grid response on it must reproduce the published verdict.
    import os
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES

    data = os.path.join(os.path.dirname(__file__), "..", "..",
                        "docs", "results", "data", "rxn4_ts_rotor.npz")
    d = np.load(data, allow_pickle=True)
    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    pes = CachedDFTPES(tuple(d["syms"].tolist()), cfg, get_backend("gpu"), max_cache=64)
    sp = classify_stationary_point(pes, np.asarray(d["x"], float).reshape(-1))
    assert sp.hessian_source == "analytic"
    assert sp.n_negative == int(d["n_neg"]) == 1
    # agreement with the published finite-difference spectrum, where it matters: the six softest
    # modes, which are what a mode count can be flipped by.
    vib = np.sort(np.asarray(sp.vib_eigenvalues, float))
    ref = np.sort(np.asarray(d["vib"], float))
    assert np.abs(vib[:6] - ref[:6]).max() < 1e-3


# --- M23: parallel finite-difference Hessian --------------------------------------------------
# The 2*3n displaced gradients are independent, so an optional gradient_map may evaluate them
# concurrently. These pin that the assembly is order-correct and that the numbers are UNCHANGED --
# a reordered or dropped gradient would corrupt a Hessian row and could flip a mode count.

def test_gradient_map_reproduces_sequential_hessian():
    from atomistic_foundation.saddle.verify import _fd_hessian
    pes = _Diatomic(-1)
    x = np.array([0.0, 0.0, 0.0, 1.2, 0.0, 0.0])
    seq = _fd_hessian(pes, x, 0.01)
    calls = []

    def gmap(geoms):                       # eager, out-of-order internally, same order returned
        calls.append(len(geoms))
        out = [None] * len(geoms)
        for i in reversed(range(len(geoms))):
            out[i] = np.asarray(pes.gradient(geoms[i]))
        return out

    par = _fd_hessian(pes, x, 0.01, gradient_map=gmap)
    assert calls == [2 * x.shape[0]]       # exactly 2*3n displaced geometries, one batch
    np.testing.assert_allclose(par, seq, rtol=0, atol=0)   # bit-identical, not merely close


def test_gradient_map_wrong_length_is_rejected():
    from atomistic_foundation.saddle.verify import _fd_hessian
    pes = _Diatomic(+1)
    x = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="expected"):
        _fd_hessian(pes, x, 0.01, gradient_map=lambda geoms: [np.zeros(6)] * (len(geoms) - 1))


def test_classifier_accepts_gradient_map():
    pes = _Diatomic(-1)
    gmap = lambda geoms: [np.asarray(pes.gradient(g)) for g in geoms]
    a = classify_stationary_point(pes, _X_EQ, gradient_map=gmap)
    b = classify_stationary_point(pes, _X_EQ)
    assert a.n_negative == b.n_negative == 1
    np.testing.assert_allclose(a.vib_eigenvalues, b.vib_eigenvalues, rtol=0, atol=0)


def test_make_gradient_map_validates_workers():
    from ts_finder.method.parallel import make_gradient_map, MAX_WORKERS
    from ts_finder.method.config import MethodConfig
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    with pytest.raises(ValueError):
        make_gradient_map(("H", "H"), cfg, workers=0)
    assert callable(make_gradient_map(("H", "H"), cfg, workers=MAX_WORKERS + 10))  # capped, not error


def test_gradient_map_retries_with_fewer_workers_on_oom(monkeypatch):
    # Two runs lost hours to CUDA OOM because the worker count was copied from a smaller,
    # uncontended job. The map must degrade instead of dying -- the numbers do not depend on the
    # schedule, so falling back to sequential is always correct.
    import ts_finder.method.parallel as P
    from ts_finder.method.config import MethodConfig

    calls = []
    real_ctx = P.mp.get_context

    class _Pool:
        def __init__(self, processes):
            calls.append(processes)
            self.n = processes

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, fn, payloads):
            if self.n > 1:
                raise RuntimeError("cudaErrorMemoryAllocation: out of memory")
            return [np.zeros(3) for _ in payloads]

    monkeypatch.setattr(P.mp, "get_context",
                        lambda kind: type("C", (), {"Pool": staticmethod(_Pool)})())
    monkeypatch.setattr(P, "_worker", lambda payload: np.zeros(3))
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    gmap = P.make_gradient_map(("H",), cfg, workers=4)
    out = gmap([np.zeros(3), np.zeros(3)])
    assert len(out) == 2
    assert calls == [4, 2]        # 4 -> 2 -> sequential; never gives up while a smaller n remains
    P.mp.get_context = real_ctx


def test_gradient_map_reraises_non_oom_errors(monkeypatch):
    # A dropped gradient would corrupt a Hessian row, so only OOM is retried -- anything else must
    # propagate rather than be silently degraded.
    import ts_finder.method.parallel as P
    from ts_finder.method.config import MethodConfig

    class _Pool:
        def __init__(self, processes):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, fn, payloads):
            raise RuntimeError("SCF did not converge")

    monkeypatch.setattr(P.mp, "get_context",
                        lambda kind: type("C", (), {"Pool": staticmethod(_Pool)})())
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    gmap = P.make_gradient_map(("H",), cfg, workers=4)
    with pytest.raises(RuntimeError, match="did not converge"):
        gmap([np.zeros(3)])


# --- M26: a refused analytic Hessian is latched onto the PES -----------------------------------

def test_out_of_memory_is_not_a_refusal():
    """A full GPU is a fact about the machine, not a verdict on the method.

    Measured 2026-09-07: a co-running certification exhausted the card mid-Hessian; the broad
    `except Exception` latched that CUDA allocation failure as "analytic Hessian unreliable", which
    silently demotes every later Hessian on that PES to 2*3n gradient solves — hours of avoidable
    DFT on a 75-atom system, for a condition that clears when the neighbour exits. Resource
    exhaustion must propagate so the run fails loudly and can simply be re-run.
    """
    class _CudaOOM(Exception):
        pass

    class _Exhausted(_Diatomic):
        calls = 0

        def hessian(self, x):
            type(self).calls += 1
            raise _CudaOOM("cudaErrorMemoryAllocation: out of memory")

    pes = _Exhausted(-1)
    with pytest.raises(_CudaOOM):
        classify_stationary_point(pes, _X_EQ)
    with pytest.raises(_CudaOOM):                      # not latched: it is asked again
        classify_stationary_point(pes, _X_EQ)
    assert _Exhausted.calls == 2
    assert getattr(pes, "_analytic_hessian_refused", None) is None

    # A plain MemoryError is the same class of failure and must behave identically.
    class _HostOOM(_Diatomic):
        def hessian(self, x):
            raise MemoryError()

    with pytest.raises(MemoryError):
        classify_stationary_point(_HostOOM(-1), _X_EQ)


def test_refusal_is_latched_and_stays_visible():
    # Measured 2026-07-30: one refused CPU-PySCF Hessian costs 121 s on 5 atoms. Re-asking at every
    # geometry is pure waste, so the refusal sticks to the PES — but the result must keep SAYING the
    # fast path was tried and refused, or a later reader sees plain "finite-difference" and cannot
    # tell a refused backend from one that never had an analytic Hessian at all.
    from ts_finder.method.hessian import AnalyticHessianUnreliable

    class _Refusing(_Diatomic):
        calls = 0

        def hessian(self, x):
            type(self).calls += 1
            raise AnalyticHessianUnreliable("injected")

    pes = _Refusing(-1)
    first = classify_stationary_point(pes, _X_EQ)
    second = classify_stationary_point(pes, _X_EQ)
    assert _Refusing.calls == 1
    assert first.hessian_source == second.hessian_source
    assert second.hessian_source.startswith("finite-difference (analytic rejected")
    assert first.n_negative == second.n_negative == 1


def test_latch_is_per_pes_not_global():
    from ts_finder.method.hessian import AnalyticHessianUnreliable

    class _Refusing(_Diatomic):
        def hessian(self, x):
            raise AnalyticHessianUnreliable("injected")

    class _Working(_Diatomic):
        def hessian(self, x):
            # exact Hessian of V = sign*(r-1)^2 at r=1: sign*2 * n n^T blocks
            p = np.asarray(x, float).reshape(2, 3)
            d = p[1] - p[0]
            r = float(np.linalg.norm(d))
            n = d / r
            nn = np.outer(n, n)
            K = self.sign * 2.0 * nn + self.sign * 2.0 * (r - 1.0) * (np.eye(3) - nn) / r
            return np.block([[K, -K], [-K, K]])

    classify_stationary_point(_Refusing(-1), _X_EQ)
    ok = classify_stationary_point(_Working(-1), _X_EQ)
    assert ok.hessian_source == "analytic"             # a different PES is unaffected
    assert ok.n_negative == 1
