import numpy as np, torch, pytest
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.pipeline.dataset import build_dataset
from atomistic_foundation.train.normalize import reference_energies
from atomistic_foundation.train.data import record_to_example
from atomistic_foundation.train.loop import train, _energy_forces_train
from atomistic_foundation.model.pes_model import PESModel


def _eval(model, data):
    em = fm = 0.0
    for ex in data:
        ep, fp = _energy_forces_train(model, ex.batch)
        em += float((ep - ex.energy) ** 2)
        fm += float(((fp - torch.tensor(np.asarray(ex.forces))) ** 2).mean())
    return em / len(data), fm / len(data)


@pytest.mark.slow
def test_normalized_model_generalizes_on_h2o():
    # H2O has ~-75 Ha absolute energy; without normalization training fails (verified). With
    # per-element reference subtraction it trains AND generalizes to held-out geometries.
    seed = Species(0, (("O", 0., 0., 0.), ("H", 0.757, 0.586, 0.), ("H", -0.757, 0.586, 0.)), 1)
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    be = get_backend("cpu")
    res = build_dataset(seed, cfg, be, n_perturb=8, n_scan=8, seed_rng=0)
    refs = reference_energies(["O", "H"], cfg, be)
    ex = [record_to_example(r, refs=refs) for r in res.records]
    assert len(ex) >= 10

    rng = np.random.default_rng(0); idx = rng.permutation(len(ex))
    ntr = int(0.7 * len(ex)); tr = [ex[i] for i in idx[:ntr]]; te = [ex[i] for i in idx[ntr:]]

    # degenerate baseline on held-out: predict TRAIN-mean energy, zero force
    emean = np.mean([e.energy for e in tr])
    deg_e = float(np.mean([(e.energy - emean) ** 2 for e in te]))
    deg_f = float(np.mean([np.mean(np.asarray(e.forces) ** 2) for e in te]))

    torch.manual_seed(0)
    model = PESModel()
    train(model, tr, epochs=120, lr=1e-2, seed=0)
    te_e, te_f = _eval(model, te)

    # GENERALIZATION: held-out energy AND force must beat the degenerate baseline (verified ~7.6x/4x)
    assert te_e < deg_e
    assert te_f < deg_f
