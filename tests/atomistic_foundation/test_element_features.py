import numpy as np
from atomistic_foundation.model.element_features import element_descriptor

def test_descriptor_shape_and_finite():
    d = element_descriptor("C")
    assert d.shape == (4,) and np.all(np.isfinite(d))

def test_si_between_c_and_ge():
    # L2 core property: Si (group 14, Z=14) sits BETWEEN C (Z=6) and Ge (Z=32) in descriptor space
    c, si, ge = element_descriptor("C"), element_descriptor("Si"), element_descriptor("Ge")
    # component-wise, Si is between C and Ge on the group-14 trend (Z and rcov both monotone down-group)
    assert np.all((si >= np.minimum(c, ge) - 1e-9) & (si <= np.maximum(c, ge) + 1e-9))
    # and strictly interior on the Z axis (index 0)
    assert min(c[0], ge[0]) < si[0] < max(c[0], ge[0])

def test_same_group_share_group_feature():
    # C, Si, Ge all group 14 -> identical (normalized) group feature (index 1)
    assert element_descriptor("C")[1] == element_descriptor("Si")[1] == element_descriptor("Ge")[1]
