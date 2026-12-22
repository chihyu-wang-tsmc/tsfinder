import pytest
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.train.normalize import reference_energies, _ATOM_GROUND_MULT


def _cfg():
    return MethodConfig(functional="pbe", basis="sto-3g", df=True)


def test_reference_energies_hydrogen_oxygen():
    refs = reference_energies(["H", "O"], _cfg(), get_backend("cpu"))
    assert set(refs) == {"H", "O"}
    # spin-correct isolated atoms, pbe/sto-3g (verified): H doublet ~-0.46, O triplet ~-73.95
    assert refs["H"] == pytest.approx(-0.4645, abs=5e-3)
    assert refs["O"] == pytest.approx(-73.9492, abs=5e-2)


def test_reference_energies_dedupes_elements():
    # repeated elements collapse to one SCF per distinct element
    refs = reference_energies(["H", "H", "O", "H"], _cfg(), get_backend("cpu"))
    assert set(refs) == {"H", "O"}


def test_reference_energies_refuses_unknown_element():
    with pytest.raises((KeyError, ValueError)):
        reference_energies(["Xx"], _cfg(), get_backend("cpu"))


def test_ground_mult_table_is_physical():
    # ground-state atomic multiplicities (physics input, not guessed at call time)
    assert _ATOM_GROUND_MULT["H"] == 2 and _ATOM_GROUND_MULT["O"] == 3
    assert _ATOM_GROUND_MULT["C"] == 3 and _ATOM_GROUND_MULT["N"] == 4
