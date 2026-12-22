import numpy as np
import torch
from atomistic_foundation.model.pes_model import PESModel
from atomistic_foundation.saddle.ml_pes import MLPES
from atomistic_foundation.saddle.neb import cineb

_SYM = ("H", "C", "N")
_X = np.array([-1.07, 0.0, 0.0, 0.0, 0.0, 0.0, 1.15, 0.0, 0.0])


def _model():
    torch.manual_seed(0)
    return PESModel()


def test_ml_pes_gradient_matches_finite_difference():
    # autodiff gradient is valid regardless of training; no SCF/backend involved
    pes = MLPES(_model(), _SYM)
    g = pes.gradient(_X)
    h = 1e-4
    g_fd = np.zeros_like(_X)
    for i in range(len(_X)):
        xp = _X.copy(); xp[i] += h
        xm = _X.copy(); xm[i] -= h
        g_fd[i] = (pes.energy(xp) - pes.energy(xm)) / (2 * h)
    assert np.allclose(g, g_fd, atol=1e-5)         # grounded max diff 8.6e-10
    assert g.shape == (9,)


def test_ml_pes_is_scf_free_and_l3_optional():
    model = _model()
    pes_default = MLPES(model, _SYM)                       # L3 defaults to zeros — no SCF, no backend
    pes_zeros = MLPES(model, _SYM, electronic_feat=np.zeros((3, 3)))
    pes_feat = MLPES(model, _SYM, electronic_feat=np.ones((3, 3)))
    # default == explicit zeros; a nonzero L3 changes the energy (proves L3 is wired through)
    assert pes_default.energy(_X) == pes_zeros.energy(_X)
    assert pes_default.energy(_X) != pes_feat.energy(_X)


def test_cineb_runs_on_ml_pes():
    pes = MLPES(_model(), _SYM)
    r0 = np.array([-1.07, 0.0, 0.0, 0.0, 0.0, 0.0, 1.15, 0.0, 0.0])
    r1 = np.array([1.60, 0.60, 0.0, 0.0, 0.0, 0.0, 1.15, 0.0, 0.0])
    res = cineb(pes, r0, r1, n_images=5, max_iter=10, climb_after=3)
    assert res.band.shape == (5, 9)
    assert np.isfinite(res.ts_energy)              # a learned-surface energy flowed through cineb
    # NOTE: no assertion that this is a CORRECT TS — the untrained surface's accuracy is out of scope
