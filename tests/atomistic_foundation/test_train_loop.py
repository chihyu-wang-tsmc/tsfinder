import numpy as np, torch, pytest
from atomistic_foundation.model.pes_model import PESModel, build_batch
from atomistic_foundation.train.loop import train, predict_energy, TrainExample


def _toy_examples():
    ex = []
    for r in (0.6, 0.9, 1.2):
        b = build_batch(["H", "H"], np.array([[0., 0., 0.], [0., 0., r]]), np.zeros((2, 3)))
        f = np.zeros((2, 3)); f[1, 2] = -2.0 * (r - 0.9)        # toy force = -dE/dr, E=(r-0.9)^2
        ex.append(TrainExample(batch=b, energy=(r - 0.9) ** 2, forces=f))
    return ex


def test_train_reduces_loss_deterministically():
    torch.manual_seed(0)
    m = PESModel()
    hist = train(m, _toy_examples(), epochs=60, lr=1e-2, seed=0)
    assert len(hist) == 60
    assert hist[-1] < 0.4 * hist[0]        # the loop + force-matching actually optimize
    # deterministic: a second identical run gives the same final loss
    torch.manual_seed(0)
    hist2 = train(PESModel(), _toy_examples(), epochs=60, lr=1e-2, seed=0)
    assert hist2[-1] == pytest.approx(hist[-1], rel=1e-6)


def test_force_only_training_reduces_force_loss():
    # w_energy=0 -> the loss is PURE force-matching. If it still drops, the force term genuinely
    # trains the model (guards against a silent regression to energy-only, which the combined
    # loss-ratio test cannot distinguish). Verified: ratio ~0.54 at these settings.
    torch.manual_seed(0)
    hist = train(PESModel(), _toy_examples(), epochs=60, lr=1e-2,
                 w_energy=0.0, w_force=1.0, seed=0)
    assert hist[-1] < 0.7 * hist[0]


def test_predict_energy_returns_scalar():
    m = PESModel()
    b = build_batch(["H", "H"], np.array([[0., 0., 0.], [0., 0., 0.9]]), np.zeros((2, 3)))
    e = predict_energy(m, b)
    assert isinstance(e, float) and np.isfinite(e)


def test_minibatch_takes_more_steps_and_fits_faster_than_full_batch():
    # Full batch = ONE optimizer step per epoch, so `epochs` IS the step count. With batch_size=1 the
    # same epoch budget takes len(examples)x more steps, so the same `epochs` fits substantially
    # better. This is the whole point of the option; assert the behavioral difference, not internals.
    torch.manual_seed(0)
    full = train(PESModel(), _toy_examples(), epochs=20, lr=1e-2, seed=0)
    torch.manual_seed(0)
    mini = train(PESModel(), _toy_examples(), epochs=20, lr=1e-2, seed=0, batch_size=1)
    assert len(mini) == len(full) == 20            # history stays one entry per epoch
    assert mini[-1] < full[-1]                     # 60 steps beat 20 steps at equal epochs


def test_full_batch_remains_the_default():
    # batch_size=None must reproduce the pre-existing full-batch behavior exactly (no silent change).
    torch.manual_seed(0)
    a = train(PESModel(), _toy_examples(), epochs=10, lr=1e-2, seed=0)
    torch.manual_seed(0)
    b = train(PESModel(), _toy_examples(), epochs=10, lr=1e-2, seed=0, batch_size=None)
    assert a == pytest.approx(b, rel=1e-12)
