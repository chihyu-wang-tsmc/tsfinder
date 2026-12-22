import numpy as np
from atomistic_foundation.pipeline import multi_dataset as md
from atomistic_foundation.pipeline.dataset import DatasetResult
from atomistic_foundation.pipeline.record import Record


def _rec(tag):
    return Record(atoms=(("H", 0., 0., 0.),), element_desc=np.zeros((1, 1)),
                  electronic_feat=np.zeros((1, 3)), energy=0.0, forces=np.zeros((1, 3)),
                  curvature=None, level="dft", origin=tag, tags=(), active_space=None)


def test_build_multi_dataset_labels_and_aggregates(monkeypatch):
    fake = {
        "wa": DatasetResult(records=(_rec("a0"), _rec("a1")), skipped=(("a2", "no conv"),)),
        "wb": DatasetResult(records=(_rec("b0"),), skipped=()),
    }
    # build_dataset is called positionally as build_dataset(seed, cfg, backend, **kw)
    monkeypatch.setattr(md, "build_dataset", lambda seed, cfg, be, **kw: fake[seed])
    seeds = {"H2O": "wa", "CH4": "wb"}   # seed VALUES stand in as fake keys; NAMES are the labels
    res = md.build_multi_dataset(seeds, cfg=None, backend=None, n_perturb=1, n_scan=1)
    assert len(res.records) == 3
    assert res.composition == ("H2O", "H2O", "CH4")
    assert res.skipped == (("H2O::a2", "no conv"),)
