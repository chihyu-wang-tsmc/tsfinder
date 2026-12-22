import numpy as np, torch, pytest
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.pipeline.multi_dataset import build_multi_dataset
from atomistic_foundation.train.normalize import reference_energies
from atomistic_foundation.train.data import record_to_example
from atomistic_foundation.train.loop import train, _energy_forces_train
from atomistic_foundation.model.pes_model import PESModel

# three closed-shell compositions; elements H/C/N/O. Geometries verified to converge (0 skipped).
_H2O = Species(0, (("O", 0., 0., 0.), ("H", 0.757, 0.586, 0.), ("H", -0.757, 0.586, 0.)), 1)
_CH4 = Species(0, (("C", 0., 0., 0.), ("H", 0.629, 0.629, 0.629), ("H", 0.629, -0.629, -0.629),
                   ("H", -0.629, 0.629, -0.629), ("H", -0.629, -0.629, 0.629)), 1)
_NH3 = Species(0, (("N", 0., 0., 0.), ("H", 0.94, 0., -0.33), ("H", -0.47, 0.81, -0.33),
                   ("H", -0.47, -0.81, -0.33)), 1)
_SEEDS = {"H2O": _H2O, "CH4": _CH4, "NH3": _NH3}


@pytest.fixture(scope="module")
def multicomp():
    # build the 3-composition dataset + references ONCE; both slow tests share it (avoids ~51 SCFs x2)
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    be = get_backend("cpu")
    res = build_multi_dataset(_SEEDS, cfg, be, n_perturb=8, n_scan=8, seed_rng=0)
    refs = reference_energies(["H", "C", "N", "O"], cfg, be)
    return res, refs


def _eval(model, data):
    em = fm = 0.0
    for ex in data:
        ep, fp = _energy_forces_train(model, ex.batch)
        em += float((ep.detach() - ex.energy) ** 2)
        fm += float(((fp.detach() - torch.tensor(np.asarray(ex.forces))) ** 2).mean())
    return em / len(data), fm / len(data)


def _degenerate(tr, te):
    # predict train-mean energy, zero force; evaluate on held-out
    emean = np.mean([e.energy for e in tr])
    de = float(np.mean([(e.energy - emean) ** 2 for e in te]))
    df = float(np.mean([np.mean(np.asarray(e.forces) ** 2) for e in te]))
    return de, df


def _train_eval(tr, te):
    torch.manual_seed(0)
    model = PESModel()
    train(model, tr, epochs=120, lr=1e-2, seed=0)
    return _eval(model, te)


@pytest.mark.slow
def test_multi_composition_generalizes_and_raw_fails(multicomp):
    res, refs = multicomp
    recs = res.records
    norm = [record_to_example(r, refs=refs) for r in recs]
    raw = [record_to_example(r) for r in recs]
    rng = np.random.default_rng(0); idx = rng.permutation(len(norm))
    ntr = int(0.7 * len(norm))
    trN = [norm[i] for i in idx[:ntr]]; teN = [norm[i] for i in idx[ntr:]]
    trR = [raw[i] for i in idx[:ntr]]; teR = [raw[i] for i in idx[ntr:]]

    # NORMALIZED: one model trained jointly on 3 compositions generalizes on mixed held-out,
    # beating the degenerate baseline on BOTH energy and force (grounded ~24x / ~2.8x).
    deN_e, deN_f = _degenerate(trN, teN)
    teN_e, teN_f = _train_eval(trN, teN)
    assert teN_e < deN_e, f"normalized held-out energy {teN_e} !< degenerate {deN_e}"
    assert teN_f < deN_f, f"normalized held-out force {teN_f} !< degenerate {deN_f}"

    # RAW: same split fails on FORCE (the honest discriminator). Raw's energy vs degenerate is NOT a
    # meaningful win — the ~35 Ha composition spread inflates the degenerate energy baseline (~222),
    # so a garbage ~11 Ha^2 fit still "beats" it. Force has no per-atom constant to exploit: raw force
    # error is worse than predicting zero (grounded 15.7 vs 0.066). Assert only the honest claim.
    deR_e, deR_f = _degenerate(trR, teR)
    teR_e, teR_f = _train_eval(trR, teR)
    assert teR_f >= deR_f, f"raw held-out force {teR_f} unexpectedly beat degenerate {deR_f}"


@pytest.mark.slow
def test_leave_one_composition_out_transfers(multicomp):
    # train on two compositions, evaluate on the third — whose unique heavy element (O/C/N) was NEVER
    # seen in training. Per-element normalization should still transfer: held-out energy AND force beat
    # degenerate for every held-out composition (grounded: H2O 9.7x/2.6x, CH4 15x/3.6x, NH3 2.7x/3.1x).
    res, refs = multicomp
    by_comp = {}
    for r, name in zip(res.records, res.composition):
        by_comp.setdefault(name, []).append(record_to_example(r, refs=refs))

    for held in _SEEDS:
        tr = [ex for name, exs in by_comp.items() if name != held for ex in exs]
        te = by_comp[held]
        de_e, de_f = _degenerate(tr, te)
        te_e, te_f = _train_eval(tr, te)
        assert te_e < de_e, f"held-out {held}: energy {te_e} !< degenerate {de_e}"
        assert te_f < de_f, f"held-out {held}: force {te_f} !< degenerate {de_f}"
