import numpy as np, pytest
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig
from atomistic_foundation.pipeline import dataset as ds
from atomistic_foundation.pipeline.dataset import build_dataset, DatasetResult

# CPU backend + config: exact names from tests/atomistic_foundation/test_labeler_cpu.py
from ts_finder.method.backends import get_backend


def _h2():
    return Species(charge=0, atoms=(("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74)), mult=1)


def _cfg():
    return MethodConfig(functional="pbe", basis="sto-3g", df=True)


def test_build_dataset_real_cpu_dft():
    res = build_dataset(_h2(), _cfg(), get_backend("cpu"), n_perturb=1, n_scan=2, seed_rng=0)
    assert isinstance(res, DatasetResult)
    assert len(res.records) >= 1
    for r in res.records:
        assert np.isfinite(r.energy)
        assert r.forces.shape == (2, 3)
    assert any(r.origin == "equilibrium" for r in res.records)
    # honest accounting: everything attempted is either a record or a skip
    assert len(res.records) + len(res.skipped) == 4  # 1 equilibrium + 2 bond_scan + 1 perturb


def test_build_dataset_deterministic():
    a = build_dataset(_h2(), _cfg(), get_backend("cpu"), n_perturb=1, n_scan=2, seed_rng=7)
    b = build_dataset(_h2(), _cfg(), get_backend("cpu"), n_perturb=1, n_scan=2, seed_rng=7)
    ea = sorted(r.energy for r in a.records)
    eb = sorted(r.energy for r in b.records)
    assert ea == pytest.approx(eb)


def test_real_dataset_record_feeds_the_model():
    # Full chain: sample -> real DFT-label -> Record -> record_to_batch -> PESModel.energy.
    # Threads a genuine build_dataset output (not a synthetic Record) through the model seam,
    # closing the one end-to-end gap the per-seam tests leave open.
    from atomistic_foundation.pipeline.adapters import record_to_batch
    from atomistic_foundation.model.pes_model import PESModel
    res = build_dataset(_h2(), _cfg(), get_backend("cpu"), n_perturb=1, n_scan=1, seed_rng=0)
    assert len(res.records) >= 1
    e = PESModel().energy(record_to_batch(res.records[0]))
    assert e.numel() == 1 and np.isfinite(e.item())


def test_build_dataset_records_skips_without_dropping(monkeypatch):
    # Force every non-equilibrium label to fail; equilibrium succeeds -> verify skip-accounting
    # with NO real SCF (fast, no GPU/heavy CPU).
    def fake_dft_label(species, cfg, backend, origin, tags=()):
        if origin != "equilibrium":
            raise RuntimeError(f"forced non-convergence for {origin}")
        return _fake_record(species, origin)
    monkeypatch.setattr(ds, "dft_label", fake_dft_label)
    res = build_dataset(_h2(), _cfg(), backend=None, n_perturb=2, n_scan=2, seed_rng=0)
    assert len(res.records) == 1 and res.records[0].origin == "equilibrium"
    assert len(res.skipped) == 4  # 2 bond_scan + 2 perturb all forced to fail
    for origin, reason in res.skipped:
        assert origin in ("bond_scan", "perturbation") and "forced" in reason
    assert len(res.records) + len(res.skipped) == 5


def _fake_record(species, origin):
    from atomistic_foundation.pipeline.record import Record
    n = species.n_atom
    return Record(atoms=species.atoms, element_desc=np.zeros((n, 4)),
                  electronic_feat=np.zeros((n, 3)), energy=-1.0,
                  forces=np.zeros((n, 3)), curvature=None, level="pbe/sto-3g",
                  origin=origin, tags=(), active_space=None)
