import numpy as np
import pytest
from atomistic_foundation.pipeline.record import Record


def _rec(active_space=None, level="wb97x-d/def2-tzvp"):
    return Record(
        atoms=(("H", 0., 0., 0.), ("H", 0., 0., 0.74)),
        element_desc=np.zeros((2, 4)),
        electronic_feat=np.zeros((2, 3)),
        energy=-1.1,
        forces=np.zeros((2, 3)),
        curvature=None,
        level=level,
        origin="equilibrium",
        tags=("test",),
        active_space=active_space,
    )


def test_record_fields():
    r = _rec()
    assert r.energy == -1.1 and r.origin == "equilibrium" and r.active_space is None


def test_mr_record_requires_active_space():
    # a record whose level is an MR method MUST carry an active space
    with pytest.raises(ValueError):
        Record(
            atoms=(("H", 0., 0., 0.),),
            element_desc=np.zeros((1, 4)),
            electronic_feat=np.zeros((1, 3)),
            energy=-0.5,
            forces=np.zeros((1, 3)),
            curvature=None,
            level="nevpt2",
            origin="equilibrium",
            tags=(),
            active_space=None,
        )
    ok = _rec(active_space=(2, 2), level="nevpt2")  # with active space -> fine
    assert ok.active_space == (2, 2)
