import numpy as np, pytest
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.pipeline.electronic import compute_l3, FOD_TEMPERATURE_K


def _cfg():
    return MethodConfig(functional="pbe", basis="sto-3g", df=True)


def _h2(r):
    return Species(charge=0, atoms=(("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, r)), mult=1)


def test_l3_shape_and_finite():
    f = compute_l3(_h2(0.74), _cfg(), get_backend("cpu"))
    assert f.shape == (2, 3) and np.all(np.isfinite(f))


def test_stretched_bond_raises_fod():
    # Closed-shell singlet H2: FOD ~0 at equilibrium, rises when stretched (static correlation)
    # — the case ground-state RKS NO occupations would miss. (Verified: 0.0 -> ~0.315.)
    eq = compute_l3(_h2(0.74), _cfg(), get_backend("cpu"))
    st = compute_l3(_h2(2.4), _cfg(), get_backend("cpu"))
    assert np.max(eq[:, 0]) < 0.15
    assert np.max(st[:, 0]) > np.max(eq[:, 0]) + 0.2


def test_open_shell_has_spin_population():
    h = Species(charge=0, atoms=(("H", 0.0, 0.0, 0.0),), mult=2)   # doublet
    f = compute_l3(h, _cfg(), get_backend("cpu"))
    assert f[0, 1] > 0.8                     # ~1 unpaired electron (verified ~1.0), from UNSMEARED mf


def test_closed_shell_spin_pop_is_zero():
    f = compute_l3(_h2(0.74), _cfg(), get_backend("cpu"))
    assert np.max(np.abs(f[:, 1])) < 1e-9    # RKS closed shell: no unsmeared calc, spin ≡ 0


def test_rotation_invariant():
    # A genuine random 3D rotation (proper, det +1) of the whole molecule must leave the per-atom
    # invariant scalars unchanged — not just an axis relabeling.
    a = compute_l3(_h2(0.9), _cfg(), get_backend("cpu"))
    rng = np.random.default_rng(0)
    R = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    if np.linalg.det(R) < 0:
        R[:, 0] = -R[:, 0]
    p = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.9]]) @ R.T
    rot = Species(charge=0, mult=1,
                  atoms=(("H", *map(float, p[0])), ("H", *map(float, p[1]))))
    b = compute_l3(rot, _cfg(), get_backend("cpu"))
    assert np.allclose(np.sort(a, axis=0), np.sort(b, axis=0), atol=1e-4)


def test_provenance_constant():
    assert FOD_TEMPERATURE_K == 5000
