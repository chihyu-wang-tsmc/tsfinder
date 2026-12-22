import numpy as np
import pytest
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.saddle.dft_pes import DFTPES
from atomistic_foundation.saddle.neb import cineb

_CFG = MethodConfig(functional="pbe", basis="sto-3g", df=True)
# displaced-from-equilibrium H2O (O at origin, two H) -> nonzero gradient, meaningful FD check
_H2O = np.array([0.0, 0.0, 0.0, 0.62, 0.62, 0.0, -0.62, 0.62, 0.0])


@pytest.mark.slow
def test_dft_pes_gradient_matches_finite_difference():
    pes = DFTPES(("O", "H", "H"), _CFG, get_backend("cpu"), mult=1)
    g = pes.gradient(_H2O)
    h = 1e-3
    g_fd = np.zeros_like(_H2O)
    for i in range(len(_H2O)):
        xp = _H2O.copy(); xp[i] += h
        xm = _H2O.copy(); xm[i] -= h
        g_fd[i] = (pes.energy(xp) - pes.energy(xm)) / (2 * h)
    assert np.linalg.norm(g) > 0.1                 # nonzero -> the match is meaningful (grounded 0.81)
    assert np.allclose(g, g_fd, atol=1e-4)         # grounded max diff 1.08e-5 (~10x headroom)


@pytest.mark.slow
def test_cineb_runs_on_dft_pes_and_reports_honest_nonconvergence():
    pes = DFTPES(("O", "H", "H"), _CFG, get_backend("cpu"), mult=1)
    # two nearby H2O geometries; a starved NEB must RUN end-to-end on the real DFT surface and
    # honestly NOT claim convergence (this milestone does not claim to find a TS).
    r0 = np.array([0.0, 0.0, 0.0, 0.60, 0.62, 0.0, -0.60, 0.62, 0.0])
    r1 = np.array([0.0, 0.0, 0.0, 0.64, 0.58, 0.0, -0.64, 0.58, 0.0])
    res = cineb(pes, r0, r1, n_images=5, max_iter=2, climb_after=100)
    assert res.band.shape == (5, 9)               # 5 images x (3 atoms * 3 coords)
    assert np.isfinite(res.ts_energy)              # a real DFT energy flowed through cineb
    assert res.converged is False                  # starved -> honest non-convergence
    assert res.iterations == 2
