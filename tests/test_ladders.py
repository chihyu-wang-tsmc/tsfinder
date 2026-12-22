# tests/test_ladders.py
import math, pytest
from gpu_dft_diagnose.systems.ladders import alkane
from gpu_dft_diagnose.systems.geometry import count_elements, min_pairwise_distance

@pytest.mark.parametrize("n", [1, 2, 5, 10])
def test_alkane_formula(n):
    s = alkane(n)
    assert count_elements(s.atoms) == {"C": 2 * n, "H": 4 * n + 2}
    assert s.formula == f"C{2*n}H{4*n+2}"

def test_alkane_no_atom_overlap():
    s = alkane(10)
    assert min_pairwise_distance(s.atoms) > 0.9   # no two atoms closer than a bond

def test_alkane_cc_bond_length():
    s = alkane(3)
    carbons = [a for a in s.atoms if a[0] == "C"]
    d = math.dist(carbons[0][1:], carbons[1][1:])
    assert math.isclose(d, 1.54, abs_tol=0.02)

def test_alkane_label_and_size():
    s = alkane(4)
    assert s.label == "alkane_n4" and s.size == 4

import math
from gpu_dft_diagnose.systems.ladders import water_cluster
from gpu_dft_diagnose.systems.geometry import count_elements, min_pairwise_distance

def test_water_formula():
    s = water_cluster(5)
    assert count_elements(s.atoms) == {"O": 5, "H": 10}

def test_water_oh_bond():
    s = water_cluster(1)
    o = next(a for a in s.atoms if a[0] == "O")
    h = next(a for a in s.atoms if a[0] == "H")
    assert math.isclose(math.dist(o[1:], h[1:]), 0.96, abs_tol=0.01)

def test_water_no_overlap():
    s = water_cluster(20)
    assert min_pairwise_distance(s.atoms) > 0.5   # within a monomer H-H ~1.5; across monomers >>


from gpu_dft_diagnose.systems.ladders import acene, LADDERS

@pytest.mark.parametrize("r,c,h", [(1, 6, 6), (2, 10, 8), (3, 14, 10)])
def test_acene_formula(r, c, h):
    s = acene(r)
    from gpu_dft_diagnose.systems.geometry import count_elements
    assert count_elements(s.atoms) == {"C": c, "H": h}

def test_acene_planar():
    s = acene(3)
    assert all(abs(a[3]) < 1e-6 for a in s.atoms)   # all z ~ 0

def test_acene_no_overlap():
    from gpu_dft_diagnose.systems.geometry import min_pairwise_distance
    assert min_pairwise_distance(acene(4).atoms) > 0.9

def test_ladders_registry():
    assert set(LADDERS) == {"alkane", "water", "acene"}
    assert LADDERS["acene"] is acene
