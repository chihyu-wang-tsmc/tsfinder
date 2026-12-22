import pytest
from ts_finder.io.species import (
    electron_count, multiplicity_from_parity, requires_uks, Species,
)

# CH4 (10 e-) + CH3S. (25 e-) = 35 e-, neutral -> doublet
CH4_CH3S = (
    ("C",0.,0.,0.), ("H",0.63,0.63,0.63), ("H",-0.63,-0.63,0.63),
    ("H",-0.63,0.63,-0.63), ("H",0.63,-0.63,-0.63),
    ("C",4.,0.,0.), ("H",3.6,1.0,0.), ("H",3.6,-0.5,0.87), ("H",3.6,-0.5,-0.87),
    ("S",5.8,0.,0.),
)

def test_electron_count_fixture():
    assert electron_count(CH4_CH3S, 0) == 35

def test_odd_electrons_give_doublet():
    assert multiplicity_from_parity(CH4_CH3S, 0) == 2          # odd -> min even = doublet
    assert requires_uks(2) is True

def test_even_electrons_give_singlet():
    ch4 = CH4_CH3S[:5]                                          # 10 e-
    assert multiplicity_from_parity(ch4, 0) == 1               # even -> min odd = singlet
    assert requires_uks(1) is False

def test_pin_wrong_parity_raises():
    with pytest.raises(ValueError):
        multiplicity_from_parity(CH4_CH3S, 0, pin=1)          # odd electrons cannot be a singlet
    with pytest.raises(ValueError):
        multiplicity_from_parity(CH4_CH3S[:5], 0, pin=2)      # even electrons cannot be a doublet

def test_pin_right_parity_ok():
    assert multiplicity_from_parity(CH4_CH3S[:5], 0, pin=3) == 3   # even -> triplet allowed

def test_species_validates_parity_inv1():
    with pytest.raises(ValueError):
        Species(charge=0, atoms=CH4_CH3S, mult=1)             # 35 e- singlet is impossible (INV-1)
    s = Species(charge=0, atoms=CH4_CH3S, mult=2)
    assert s.n_elec == 35 and s.spin == 1 and s.n_atom == 10

def test_species_covers_silicon():
    sih4 = (("Si",0.,0.,0.),("H",0.86,0.86,0.86),("H",-0.86,-0.86,0.86),
            ("H",-0.86,0.86,-0.86),("H",0.86,-0.86,-0.86))
    assert electron_count(sih4, 0) == 18                       # Si(14)+4H = 18
    assert multiplicity_from_parity(sih4, 0) == 1

def test_pyscf_atom_string():
    s = Species(0, (("Ne", 0.0, 0.0, 0.0),), 1)   # Ne: 10 e-, singlet
    assert s.pyscf_atom() == "Ne 0.0 0.0 0.0"
