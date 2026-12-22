import math
from gpu_dft_diagnose.analyze.amdahl import amdahl_ceiling, joint_ceiling

def test_worked_check():
    assert math.isclose(amdahl_ceiling(0.15), 1.1764705882, abs_tol=1e-6)

def test_half():
    assert math.isclose(amdahl_ceiling(0.5), 2.0, abs_tol=1e-9)

def test_approaches_infinity():
    assert amdahl_ceiling(0.999) > 100

def test_joint():
    assert math.isclose(joint_ceiling([0.3, 0.2]), 2.0, abs_tol=1e-9)

def test_total_ge_one_is_inf():
    assert joint_ceiling([0.6, 0.6]) == math.inf
