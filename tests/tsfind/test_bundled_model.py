"""The `esen` surface must load from the checkpoint in `models/`, with no HuggingFace access.

fairchem-core 2.27 made `inference_settings` mandatory, which broke every learned surface while
`doctor` blamed the licence. The load test runs wherever fairchem-core is installed
(`--with fairchem-core`); the others need nothing.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from tsfind import surfaces

ESEN = "esen-sm-conserving-all-omol"


def test_bundled_checkpoint_is_the_published_file():
    weights, _ = surfaces.bundled_checkpoint(ESEN)
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == (
        "01f63da2d071e39fc46a5f22f8369d0fc9de317ab2ef361a76603f5661238025")


def test_missing_or_unbundled_models_fall_back_to_the_hub(tmp_path, monkeypatch):
    assert surfaces.bundled_checkpoint("uma-s-1p1") is None
    monkeypatch.setattr(surfaces, "MODELS_DIR", tmp_path)
    assert surfaces.bundled_checkpoint(ESEN) is None


def test_esen_loads_offline_and_reproduces_the_hub_result(monkeypatch):
    pytest.importorskip("fairchem.core")
    from ase.io import read
    from fairchem.core import pretrained_mlip

    def no_hub(*args, **kwargs):
        raise AssertionError("esen must not go to HuggingFace while the checkpoint is bundled")

    monkeypatch.setattr(pretrained_mlip, "get_predict_unit", no_hub)
    root = surfaces.MODELS_DIR.parent
    atoms = read(root / "data" / "ts_samples" / "rxn1_acyclic_26.xyz", index=0)
    pes = surfaces.make_surface("esen", atoms.get_chemical_symbols(), device="cpu")
    x = atoms.get_positions().reshape(-1)
    # Reference: the same model loaded by name from facebook/OMol25, fairchem-core 2.27.0, CPU.
    assert pes.energy(x) * surfaces.EV == pytest.approx(-105168.00391, abs=1e-2)
    assert np.abs(pes.gradient(x)).max() * surfaces.EV == pytest.approx(1.33038, abs=1e-3)
