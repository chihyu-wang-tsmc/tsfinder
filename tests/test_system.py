# tests/test_system.py
from gpu_dft_diagnose.systems.system import System

def make():
    return System(label="water_m1", size=1,
                  atoms=(("O", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.96), ("H", 0.93, 0.0, -0.24)))

def test_formula_and_natom():
    s = make()
    assert s.formula == "H2O"
    assert s.n_atom == 3

def test_pyscf_atom_string():
    s = make()
    assert s.pyscf_atom() == "O 0.0 0.0 0.0; H 0.0 0.0 0.96; H 0.93 0.0 -0.24"

def test_xyz_block_header():
    s = make()
    lines = s.to_xyz_block().splitlines()
    assert lines[0] == "3"
    assert lines[1] == "water_m1 H2O"
    assert lines[2].startswith("O ")

def test_system_is_frozen():
    import dataclasses, pytest
    s = make()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.size = 2
