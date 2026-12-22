import numpy as np, torch, pytest
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.pipeline.dataset import build_dataset
from atomistic_foundation.train.data import record_to_example
from atomistic_foundation.train.loop import train, _energy_forces_train
from atomistic_foundation.model.pes_model import PESModel


def _force_mse(model, examples):
    tot = 0.0
    for ex in examples:
        _, f_pred = _energy_forces_train(model, ex.batch)
        tot += float(((f_pred - torch.tensor(np.asarray(ex.forces))) ** 2).mean())
    return tot / len(examples)


@pytest.mark.slow
def test_model_fits_real_h2_dft_pes():
    # Real DFT H2 bond-scan + perturbations -> training examples -> train -> the model must fit the
    # PES SHAPE (forces), not just the near-constant energy.
    seed = Species(charge=0, atoms=(("H", 0., 0., 0.), ("H", 0., 0., 0.74)), mult=1)
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    res = build_dataset(seed, cfg, get_backend("cpu"), n_perturb=2, n_scan=6, seed_rng=0)
    examples = [record_to_example(r) for r in res.records]
    assert len(examples) >= 5                       # a real dataset was produced
    torch.manual_seed(0)
    model = PESModel()
    hist = train(model, examples, epochs=80, lr=1e-2, seed=0)
    assert hist[-1] < 0.25 * hist[0]                # training loss drops (machinery works)

    # DISCRIMINATING check (the real signal): H2's energy spread is tiny, so a degenerate
    # "predict-mean-energy, zero-force" model already fits the ENERGY nearly perfectly — a loss
    # drop alone is NOT evidence of learning the surface. The forces are the PES shape (gradient);
    # a zero-force model cannot fit them. Require the trained force error to beat that baseline.
    zero_force_mse = float(np.mean([np.mean(np.asarray(ex.forces) ** 2) for ex in examples]))
    trained_force_mse = _force_mse(model, examples)
    assert trained_force_mse < 0.4 * zero_force_mse  # forces genuinely fit (verified ~5.2x below)
