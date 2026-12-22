import numpy as np
import pytest
from atomistic_foundation.saddle.pes import MullerBrown, DoubleWell
from atomistic_foundation.saddle.neb import cineb


def test_cineb_finds_muller_brown_path_limiting_saddle():
    res = cineb(MullerBrown(), [-0.558, 1.442], [0.623, 0.028])
    assert res.converged is True
    assert np.linalg.norm(res.ts_position - np.array([-0.822, 0.624])) < 0.01
    assert abs(res.ts_energy - (-40.67)) < 0.5


def test_cineb_finds_double_well_saddle_at_origin():
    # even n_images so NO image starts exactly on the saddle (t=0.5) -> the climb must genuinely
    # move the highest image to the origin, not just report a coincidentally-placed image.
    res = cineb(DoubleWell(), [-1.0, 0.0], [1.0, 0.0], n_images=16)
    assert res.converged is True
    assert np.linalg.norm(res.ts_position - np.array([0.0, 0.0])) < 0.02
    assert abs(res.ts_energy - 1.0) < 0.05


def test_cineb_rejects_too_few_images():
    with pytest.raises(ValueError, match="n_images"):
        cineb(DoubleWell(), [-1.0, 0.0], [1.0, 0.0], n_images=2)


def test_cineb_reports_honest_nonconvergence_when_starved():
    res = cineb(MullerBrown(), [-0.558, 1.442], [0.623, 0.028], max_iter=5)
    assert res.converged is False          # did NOT claim a convergence it never reached
    assert res.iterations == 5


def test_cineb_uses_initial_band_instead_of_linear_interpolation():
    # A straight Cartesian line can drag atoms through each other; a caller-supplied path avoids that.
    # Prove the band actually STARTS from initial_band: run one iteration from a strongly-offset band
    # and check the interior stayed near it, not near the linear interpolation.
    pes = DoubleWell()
    r0, r1 = np.array([-1.0, 0.0]), np.array([1.0, 0.0])
    linear = np.array([r0 + (r1 - r0) * t for t in np.linspace(0, 1, 5)])
    curved = linear.copy()
    curved[1:-1, 1] += 1.5                      # lift the interior far off the straight line
    res = cineb(pes, r0, r1, n_images=5, max_iter=1, climb_after=0, initial_band=curved)
    assert np.linalg.norm(res.band[1:-1] - curved[1:-1]) < np.linalg.norm(res.band[1:-1] - linear[1:-1])
    assert np.allclose(res.band[0], r0) and np.allclose(res.band[-1], r1)   # endpoints still fixed


def test_cineb_initial_band_validates_shape_and_endpoints():
    pes = DoubleWell()
    r0, r1 = np.array([-1.0, 0.0]), np.array([1.0, 0.0])
    good = np.array([r0 + (r1 - r0) * t for t in np.linspace(0, 1, 5)])
    with pytest.raises(ValueError):
        cineb(pes, r0, r1, n_images=5, initial_band=good[:4])        # wrong n_images
    with pytest.raises(ValueError):
        cineb(pes, r0, r1, n_images=5, initial_band=good[:, :1])     # wrong dimension
    bad = good.copy(); bad[0] = bad[0] + 0.5                          # endpoint doesn't match r_start
    with pytest.raises(ValueError):
        cineb(pes, r0, r1, n_images=5, initial_band=bad)
