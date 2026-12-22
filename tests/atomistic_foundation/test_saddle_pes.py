import numpy as np
from atomistic_foundation.saddle.pes import MullerBrown, DoubleWell


def _fd_grad(pes, x, h=1e-6):
    g = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        xp = x.copy(); xp[i] += h
        xm = x.copy(); xm[i] -= h
        g[i] = (pes.energy(xp) - pes.energy(xm)) / (2 * h)
    return g


def test_muller_brown_analytic_gradient_matches_fd():
    mb = MullerBrown()
    for p in [np.array([-0.5, 1.0]), np.array([0.2, 0.3]), np.array([0.6, 0.1])]:
        assert np.allclose(mb.gradient(p), _fd_grad(mb, p), atol=1e-4)


def test_muller_brown_saddle_energies_match_published():
    mb = MullerBrown()
    assert abs(mb.energy(np.array([-0.822, 0.624])) - (-40.67)) < 0.1
    assert abs(mb.energy(np.array([0.212, 0.293])) - (-72.25)) < 0.1


def test_double_well_gradient_matches_fd_and_zero_at_critical_points():
    dw = DoubleWell()
    for p in [np.array([-0.7, 0.3]), np.array([0.4, -0.2])]:
        assert np.allclose(dw.gradient(p), _fd_grad(dw, p), atol=1e-6)
    assert np.allclose(dw.gradient(np.array([0.0, 0.0])), [0.0, 0.0])   # saddle
    assert np.allclose(dw.gradient(np.array([1.0, 0.0])), [0.0, 0.0])   # minimum
    assert np.allclose(dw.gradient(np.array([-1.0, 0.0])), [0.0, 0.0])  # minimum
