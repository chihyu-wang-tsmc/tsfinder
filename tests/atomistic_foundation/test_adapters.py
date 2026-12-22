import numpy as np, pytest
from ts_finder.io.species import Species
from atomistic_foundation.pipeline.sampler import SampledGeom, sample_geometries
from atomistic_foundation.pipeline.record import Record
from atomistic_foundation.pipeline.adapters import species_from_sampled, record_to_batch
from atomistic_foundation.model.pes_model import PESModel


def _h2():
    return Species(charge=0, atoms=(("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74)), mult=1)


def test_species_from_sampled_preserves_charge_mult_elements():
    seed = _h2()
    g = sample_geometries(seed, n_perturb=1, n_scan=0, seed=0)[-1]  # a perturbation
    sp = species_from_sampled(seed, g)
    assert sp.charge == seed.charge and sp.mult == seed.mult
    assert [a[0] for a in sp.atoms] == [a[0] for a in seed.atoms]
    # coordinates come from the sampled geom, not the seed
    assert [a[1:] for a in sp.atoms] == [a[1:] for a in g.atoms]


def test_species_from_sampled_radical_parity_holds():
    # CH3 radical: 6+3=9 electrons -> odd -> doublet. A coordinate variant stays a valid doublet.
    seed = Species(charge=0, mult=2,
                   atoms=(("C", 0.0, 0.0, 0.0), ("H", 1.08, 0.0, 0.0),
                          ("H", -0.54, 0.94, 0.0), ("H", -0.54, -0.94, 0.0)))
    g = sample_geometries(seed, n_perturb=1, n_scan=0, seed=1)[-1]
    sp = species_from_sampled(seed, g)   # must not raise (INV-1 preserved)
    assert sp.mult == 2


def test_species_from_sampled_rejects_element_mismatch():
    seed = _h2()
    bad = SampledGeom((("H", 0.0, 0.0, 0.0), ("He", 0.0, 0.0, 0.74)), "perturbation")
    # match= isolates the adapter's own guard: H->He also flips electron parity, so a bare
    # `raises(ValueError)` would pass on Species.__post_init__'s parity check even if the guard
    # were removed. Asserting the message proves the adapter raised, not the constructor.
    with pytest.raises(ValueError, match="element mismatch"):
        species_from_sampled(seed, bad)


def test_record_to_batch_round_trips_into_model():
    atoms = (("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74))
    rec = Record(atoms=atoms, element_desc=np.zeros((2, 4)),
                 electronic_feat=np.zeros((2, 3)), energy=-1.1,
                 forces=np.zeros((2, 3)), curvature=None,
                 level="pbe/sto-3g", origin="equilibrium", tags=(), active_space=None)
    batch = record_to_batch(rec)
    e = PESModel().energy(batch)
    assert e.numel() == 1 and np.isfinite(e.item())
