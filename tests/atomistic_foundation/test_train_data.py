import numpy as np
import pytest
from atomistic_foundation.pipeline.record import Record
from atomistic_foundation.train.data import record_to_example, BOHR_PER_ANGSTROM
from atomistic_foundation.train.loop import predict_energy
from atomistic_foundation.model.pes_model import PESModel


def _record():
    atoms = (("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74))
    forces_ha_bohr = np.array([[0., 0., -0.1], [0., 0., 0.1]])     # Ha/Bohr
    return Record(atoms=atoms, element_desc=np.zeros((2, 4)),
                  electronic_feat=np.zeros((2, 3)), energy=-1.1,
                  forces=forces_ha_bohr, curvature=None, level="pbe/sto-3g",
                  origin="equilibrium", tags=(), active_space=None)


def test_record_to_example_converts_force_units():
    ex = record_to_example(_record())
    assert ex.energy == -1.1
    # Ha/Bohr -> Ha/Angstrom: divide by Bohr-per-Angstrom
    expected = np.array([[0., 0., -0.1], [0., 0., 0.1]]) / BOHR_PER_ANGSTROM
    assert np.allclose(ex.forces, expected)
    # the batch feeds the model
    e = predict_energy(PESModel(), ex.batch)
    assert np.isfinite(e)


def test_record_to_example_subtracts_reference_energy():
    from atomistic_foundation.train.data import record_to_example
    atoms = (("O", 0., 0., 0.), ("H", 0., 0., 0.96), ("H", 0.93, 0., -0.24))
    forces = np.zeros((3, 3)); forces[0, 2] = 0.05
    rec = Record(atoms=atoms, element_desc=np.zeros((3, 4)), electronic_feat=np.zeros((3, 3)),
                 energy=-75.2, forces=forces, curvature=None, level="pbe/sto-3g",
                 origin="equilibrium", tags=(), active_space=None)
    refs = {"O": -73.9, "H": -0.46}
    ex = record_to_example(rec, refs=refs)
    # target energy = total - (E_O + 2 E_H); forces unchanged (reference is a per-atom constant)
    assert ex.energy == pytest.approx(-75.2 - (-73.9 + 2 * -0.46))
    assert np.allclose(ex.forces, forces / 0.52917721)   # still Ha/Bohr -> Ha/Ang, unshifted
    # refs=None keeps the old behavior
    assert record_to_example(rec).energy == -75.2
