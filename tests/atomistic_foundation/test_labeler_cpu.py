import numpy as np, pytest
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.pipeline.labeler import dft_label, mr_label, _assert_cas_spin

CI = MethodConfig(functional="pbe", basis="sto-3g", df=True)

def _h2(): return Species(0, (("H",0.,0.,0.),("H",0.,0.,0.74)), 1)

def test_dft_label_produces_energy_and_forces():
    r = dft_label(_h2(), CI, get_backend("cpu"), origin="equilibrium")
    assert np.isfinite(r.energy) and r.forces.shape == (2,3)
    assert r.element_desc.shape == (2,4) and r.origin == "equilibrium"
    assert "pbe" in r.level and r.active_space is None

def test_dft_label_records_fod_temperature_provenance():
    # The L3 FOD column is a finite-T quantity; the Record must carry the smearing temperature so
    # FODs at different temperatures are never conflated in the same column.
    r = dft_label(_h2(), CI, get_backend("cpu"), origin="equilibrium", tags=("seed",))
    assert "seed" in r.tags and any(t.startswith("fodT") for t in r.tags)

def test_mr_label_requires_active_space():
    with pytest.raises(ValueError):
        mr_label(_h2(), active_space=None, functional_basis="sto-3g", backend=get_backend("cpu"))

def test_mr_label_carries_active_space():
    r = mr_label(_h2(), active_space=(2,2), functional_basis="sto-3g", backend=get_backend("cpu"))
    assert r.active_space == (2,2) and "nevpt2" in r.level.lower() and np.isfinite(r.energy)

def test_mr_label_auto_selects_active_space_via_avas():
    r = mr_label(_h2(), active_space=None, functional_basis="sto-3g",
                 backend=get_backend("cpu"), ao_labels=["H 1s"])
    assert r.active_space is not None and r.active_space[1] > 0        # (n_elec, n_orb) recorded
    assert any(t.startswith("avas_margin=") for t in r.tags)          # margin provenance recorded
    assert "nevpt2" in r.level.lower()

def test_mr_label_raises_without_any_active_space_source():
    with pytest.raises(ValueError):
        mr_label(_h2(), active_space=None, functional_basis="sto-3g",
                 backend=get_backend("cpu"), ao_labels=None)

def test_assert_cas_spin_passes_on_correct_spin():
    _assert_cas_spin(0.0, mult=1)      # singlet CAS, ideal 0
    _assert_cas_spin(0.75, mult=2)     # doublet CAS, ideal 0.75
    _assert_cas_spin(2.0, mult=3)      # triplet CAS, ideal 2.0

def test_assert_cas_spin_raises_on_wrong_spin():
    with pytest.raises(RuntimeError, match="spin contamination"):
        _assert_cas_spin(0.0, mult=2)  # a singlet-spin CAS for a doublet species = wrong spin
    with pytest.raises(RuntimeError, match="spin contamination"):
        _assert_cas_spin(2.0, mult=2)  # a triplet-spin CAS for a doublet species

def test_mr_label_refuses_open_shell_avas_autoselect():
    # Open-shell AVAS auto-select is gated on radical CASSCF convergence/active-space tuning
    # (AVAS spin itself is correct) -> refuse rather than emit an unverified radical reference.
    ch3 = Species(0, (("C",0.,0.,0.),("H",1.08,0.,0.),
                      ("H",-0.54,0.94,0.),("H",-0.54,-0.94,0.)), 2)  # doublet radical
    with pytest.raises(NotImplementedError):
        mr_label(ch3, active_space=None, functional_basis="sto-3g",
                 backend=get_backend("cpu"), ao_labels=["C 2p"])
