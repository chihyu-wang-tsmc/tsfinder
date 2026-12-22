import warnings

import numpy as np
import pytest
from atomistic_foundation.saddle.minimize import (
    fire_minimize, MinimizeResult, UnconvergedMinimization, _fmax,
)


class _OneAtomWell:
    """Single-'atom' analytic PES: V = (x^2-1)^2 + y^2 + z^2, minimum at (1,0,0).
    Flat (3,) coordinate vector — structurally a PES; keeps the (n,3) fmax reshape valid without DFT."""

    def energy(self, x):
        x = np.asarray(x, float)
        return float((x[0] ** 2 - 1.0) ** 2 + x[1] ** 2 + x[2] ** 2)

    def gradient(self, x):
        x = np.asarray(x, float)
        return np.array([4.0 * x[0] * (x[0] ** 2 - 1.0), 2.0 * x[1], 2.0 * x[2]])


def test_relaxes_to_known_minimum():
    res = fire_minimize(_OneAtomWell(), np.array([0.7, 0.3, -0.2]), fmax_tol=1e-3)
    assert isinstance(res, MinimizeResult)
    assert res.converged is True
    assert res.fmax < 1e-3
    assert np.allclose(res.x, [1.0, 0.0, 0.0], atol=1e-3)
    assert res.energy < 1e-6            # well minimum value is 0


def test_already_converged_returns_immediately():
    res = fire_minimize(_OneAtomWell(), np.array([1.0, 0.0, 0.0]), fmax_tol=1e-3)
    assert res.converged is True
    assert res.iterations == 1          # top-of-loop check fires before any step
    assert np.allclose(res.x, [1.0, 0.0, 0.0])


def test_rejects_bad_shape():
    with pytest.raises(ValueError):
        fire_minimize(_OneAtomWell(), np.zeros((3, 1)))     # not 1-D
    with pytest.raises(ValueError):
        fire_minimize(_OneAtomWell(), np.zeros(4))          # length not a multiple of 3


def _dft_hcn_pes():
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES

    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    return CachedDFTPES(("H", "C", "N"), cfg, get_backend("cpu"))


@pytest.mark.slow
def test_dft_relaxes_bad_hnc_guess_to_minimum():
    # bad HNC guess: DFT fmax ~1.39 (grounded) — NOT a minimum; must move far to a real minimum
    x0 = np.array([1.60, 0.60, 0.0, 0.0, 0.0, 0.0, 1.15, 0.0, 0.0])
    pes = _dft_hcn_pes()
    f_start = _fmax(-pes.gradient(x0))
    res = fire_minimize(pes, x0, fmax_tol=0.05, max_iter=200)
    assert f_start > 1.0                 # started far from a minimum
    assert res.converged is True         # relaxed to a real minimum
    assert res.fmax < 0.05
    assert not np.allclose(res.x, x0, atol=1e-2)   # geometry actually moved


@pytest.mark.slow
def test_dft_settles_near_minimum_hcn():
    # HCN is already near a minimum (DFT fmax ~0.28, grounded). Different failure mode: the larger
    # dt0/dtmax defaults (0.1/0.3) must SETTLE a near-stationary geometry, not kick it away.
    x0 = np.array([-1.07, 0.0, 0.0, 0.0, 0.0, 0.0, 1.15, 0.0, 0.0])
    pes = _dft_hcn_pes()
    f_start = _fmax(-pes.gradient(x0))
    res = fire_minimize(pes, x0, fmax_tol=0.05, max_iter=200)
    assert f_start < 1.0                 # started near a minimum
    assert res.converged is True         # settled, not kicked away
    assert res.fmax < 0.05
    p = res.x.reshape(3, 3)
    assert np.linalg.norm(p[1] - p[2]) < 1.5   # C-N stayed bonded (grounded ~1.20 A)


def test_unconverged_result_warns():
    """Hitting max_iter must not be silent.

    Regression for a real defect, not a style preference: rxn 6's IRC landing was published as a
    stationary point at +0.230 eV by a script that computed `.converged` and never looked at it. The
    true relaxed value was +0.030 eV. `.converged` was always right; nothing forced anyone to read
    it.
    """
    with pytest.warns(UnconvergedMinimization, match="did not converge"):
        res = fire_minimize(_OneAtomWell(), np.array([0.7, 0.3, -0.2]), fmax_tol=1e-8, max_iter=2)
    assert res.converged is False
    assert res.fmax >= 1e-8


def test_converged_result_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnconvergedMinimization)
        res = fire_minimize(_OneAtomWell(), np.array([0.7, 0.3, -0.2]), fmax_tol=1e-3)
    assert res.converged is True
