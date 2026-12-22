import math
from gpu_dft_diagnose.systems.geometry import (
    count_elements, min_pairwise_distance, formula_from_atoms,
)

def test_count_elements():
    atoms = [("C", 0, 0, 0), ("H", 1, 0, 0), ("H", 0, 1, 0), ("C", 2, 0, 0)]
    assert count_elements(atoms) == {"C": 2, "H": 2}

def test_formula_hill_notation():
    atoms = [("C", 0, 0, 0)] * 6 + [("H", 0, 0, 0)] * 14
    assert formula_from_atoms(atoms) == "C6H14"

def test_formula_single_atom_no_digit():
    atoms = [("O", 0, 0, 0), ("H", 0, 0, 0), ("H", 0, 0, 0)]
    assert formula_from_atoms(atoms) == "H2O"

def test_min_pairwise_distance():
    atoms = [("H", 0, 0, 0), ("H", 0, 0, 0.74), ("H", 5, 5, 5)]
    assert math.isclose(min_pairwise_distance(atoms), 0.74, abs_tol=1e-9)
