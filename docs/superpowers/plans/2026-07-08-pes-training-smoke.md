# PES Training + Learning Smoke Test — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the equivariant PES model on energy+force targets and prove it fits a real DFT PES — the first milestone that actually trains the model.

**Architecture:** `train/loop.py` runs an Adam energy+force-matching loop (forces via a `create_graph=True` forward so the force-loss backprops); `train/data.py` bridges pipeline `Record`s to training examples with correct Ha/Bohr→Ha/Å force conversion; a slow real-DFT test shows the model fits an H₂ DFT PES.

**Tech Stack:** Python 3.12, uv, torch (float64), e3nn (via the existing `PESModel`), numpy, pyscf (CPU, slow test only). Reuses `PESModel`/`build_batch` (M0), `record_to_batch` (adapters), `build_dataset` (pipeline).

## Global Constraints

- Never bare `pip` — use `uv`.
- Python 3.12; tests under `tests/atomistic_foundation/`. Real-DFT tests are `@pytest.mark.slow` (marker registered in `pyproject.toml`); default CI is `-m "not slow"`.
- **Honest reporting (binding):** the "learns a real PES" test asserts a real training-loss DROP on real DFT data, NOT an accuracy threshold and NOT strong generalization — do not overclaim. If the tiny CI model fits poorly, report it as a finding (signal for a bigger model), don't loosen assertions to hide it. Force units MUST be converted Ha/Bohr→Ha/Å explicitly (factor `1/0.52917721`), never silently mixed. The training forward's `create_graph=True` is deliberate; the inference `energy_forces` stays `create_graph=False`.
- Commit trailer (both lines):
  ```
  Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01Duay6GrJXiFaUoaShv5tEc
  ```

---

### Task 1: `train/loop.py` — energy+force training loop

**Files:**
- Create: `atomistic_foundation/train/__init__.py` (empty), `atomistic_foundation/train/loop.py`
- Test: `tests/atomistic_foundation/test_train_loop.py`

**Interfaces:**
- Consumes: `PESModel` + `build_batch`/`Batch` (from `atomistic_foundation.model.pes_model`); torch.
- Produces: frozen `TrainExample(batch, energy: float, forces: np.ndarray)` (forces (n,3), Ha/Å); `train(model, examples, *, epochs, lr=1e-2, w_energy=1.0, w_force=1.0, seed=0) -> list[float]` (per-epoch loss history); `predict_energy(model, batch) -> float`.

- [ ] **Step 1: Write the failing test**

```python
# tests/atomistic_foundation/test_train_loop.py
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


def test_predict_energy_returns_scalar():
    m = PESModel()
    b = build_batch(["H", "H"], np.array([[0., 0., 0.], [0., 0., 0.9]]), np.zeros((2, 3)))
    e = predict_energy(m, b)
    assert isinstance(e, float) and np.isfinite(e)
```

- [ ] **Step 2: Run → FAIL** (`uv run pytest tests/atomistic_foundation/test_train_loop.py -v` → ImportError).

- [ ] **Step 3: Implement** — `atomistic_foundation/train/__init__.py` (empty); `atomistic_foundation/train/loop.py`:

```python
"""Energy+force training loop for the equivariant PES model.

Force-matching needs forces that are differentiable w.r.t. model parameters, so the training
forward computes them with `create_graph=True` (double-backward through the e3nn tensor products)
— unlike the inference `PESModel.energy_forces`, which uses `create_graph=False`.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class TrainExample:
    batch: object          # pes_model.Batch
    energy: float          # target energy (Hartree)
    forces: np.ndarray     # target forces (n,3), Ha/Angstrom


def _energy_forces_train(model, batch):
    """Forward with create_graph=True so the force is differentiable w.r.t. parameters."""
    pos = torch.tensor(batch.positions, dtype=torch.float64, requires_grad=True)
    ns = torch.tensor(batch.node_scalars, dtype=torch.float64)
    es = torch.tensor(batch.edge_src, dtype=torch.long)
    ed = torch.tensor(batch.edge_dst, dtype=torch.long)
    energy = model._forward(pos, ns, es, ed)
    (grad,) = torch.autograd.grad(energy, pos, create_graph=True)
    return energy, -grad


def train(model, examples, *, epochs: int, lr: float = 1e-2,
          w_energy: float = 1.0, w_force: float = 1.0, seed: int = 0) -> list:
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.zeros((), dtype=torch.float64)
        for ex in examples:
            e_pred, f_pred = _energy_forces_train(model, ex.batch)
            f_tgt = torch.tensor(np.asarray(ex.forces), dtype=torch.float64)
            loss = loss + w_energy * (e_pred - ex.energy) ** 2 + w_force * ((f_pred - f_tgt) ** 2).mean()
        loss.backward()
        opt.step()
        history.append(float(loss))
    return history


def predict_energy(model, batch) -> float:
    with torch.no_grad():
        return float(model.energy(batch))
```

- [ ] **Step 4: Run → PASS** (2 passed). If the loss-drop is marginal, the plan verified 0.73→0.062 at these settings — do NOT loosen the 0.4 factor; investigate the loop instead.

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/train/__init__.py atomistic_foundation/train/loop.py tests/atomistic_foundation/test_train_loop.py
git commit -m "feat(af): energy+force training loop (force-matching via create_graph)"
```

---

### Task 2: `train/data.py` — pipeline Record → training example (unit-correct)

**Files:**
- Create: `atomistic_foundation/train/data.py`
- Test: `tests/atomistic_foundation/test_train_data.py`

**Interfaces:**
- Consumes: `atomistic_foundation.pipeline.record.Record`; `atomistic_foundation.pipeline.adapters.record_to_batch`; `TrainExample` (Task 1).
- Produces: `BOHR_PER_ANGSTROM = 0.52917721`; `record_to_example(record) -> TrainExample` — `record_to_batch(record)` for the geometry/features, `record.energy` for the target energy, and `record.forces` **converted Ha/Bohr → Ha/Å** by dividing by `BOHR_PER_ANGSTROM`.

- [ ] **Step 1: Write the failing test**

```python
# tests/atomistic_foundation/test_train_data.py
import numpy as np
from atomistic_foundation.pipeline.record import Record
from atomistic_foundation.train.data import record_to_example, BOHR_PER_ANGSTROM
from atomistic_foundation.train.loop import predict_energy
from atomistic_foundation.model.pes_model import PESModel


def _record():
    atoms = (("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74))
    forces_ha_bohr = np.array([[0., 0., -0.1], [0., 0., 0.1]])     # Ha/Bohr
    return Record(atoms=atoms, element_desc=np.zeros((2, 4)),
                  electronic_feat=np.zeros((2, 3)), energy=-1.1,
                  forces=forces_ha_bohr, curvature=None, level="pbe/sto-3g",
                  origin="equilibrium", tags=(), active_space=None)


def test_record_to_example_converts_force_units():
    ex = record_to_example(_record())
    assert ex.energy == -1.1
    # Ha/Bohr -> Ha/Angstrom: divide by Bohr-per-Angstrom
    expected = np.array([[0., 0., -0.1], [0., 0., 0.1]]) / BOHR_PER_ANGSTROM
    assert np.allclose(ex.forces, expected)
    # the batch feeds the model
    e = predict_energy(PESModel(), ex.batch)
    assert np.isfinite(e)
```

- [ ] **Step 2: Run → FAIL** (ImportError).

- [ ] **Step 3: Implement `atomistic_foundation/train/data.py`**

```python
"""Bridge pipeline Records to training examples, with correct force-unit conversion.

Record forces are Ha/Bohr (from compute_gradient); positions and the model are in Angstrom, so
target forces must be converted to Ha/Angstrom before force-matching — otherwise the loss mixes
length units. This is the M0-flagged unit debt, resolved at the training boundary.
"""
from __future__ import annotations
import numpy as np
from ..pipeline.adapters import record_to_batch
from .loop import TrainExample

BOHR_PER_ANGSTROM = 0.52917721


def record_to_example(record) -> TrainExample:
    forces_ha_ang = np.asarray(record.forces, dtype=float) / BOHR_PER_ANGSTROM
    return TrainExample(batch=record_to_batch(record),
                        energy=float(record.energy), forces=forces_ha_ang)
```

- [ ] **Step 4: Run → PASS** (1 passed).

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/train/data.py tests/atomistic_foundation/test_train_data.py
git commit -m "feat(af): Record->TrainExample bridge with Ha/Bohr->Ha/Ang force conversion"
```

---

### Task 3: real-DFT learning smoke test (slow) — model fits an H₂ PES

**Files:**
- Test: `tests/atomistic_foundation/test_train_integration.py`

**Interfaces:**
- Consumes: `build_dataset` (`atomistic_foundation.pipeline.dataset`), `record_to_example` (Task 2), `train` (Task 1), `get_backend`/`MethodConfig` (ts_finder), `Species` (ts_finder).

- [ ] **Step 1: Write the failing/slow test**

```python
# tests/atomistic_foundation/test_train_integration.py
import numpy as np, torch, pytest
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.pipeline.dataset import build_dataset
from atomistic_foundation.train.data import record_to_example
from atomistic_foundation.train.loop import train
from atomistic_foundation.model.pes_model import PESModel


@pytest.mark.slow
def test_model_fits_real_h2_dft_pes():
    # Real DFT H2 bond-scan + perturbations -> training examples -> train -> loss must drop.
    seed = Species(charge=0, atoms=(("H", 0., 0., 0.), ("H", 0., 0., 0.74)), mult=1)
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    res = build_dataset(seed, cfg, get_backend("cpu"), n_perturb=2, n_scan=6, seed_rng=0)
    examples = [record_to_example(r) for r in res.records]
    assert len(examples) >= 5                       # a real dataset was produced
    torch.manual_seed(0)
    hist = train(PESModel(), examples, epochs=80, lr=1e-2, seed=0)
    # honest claim: the architecture reduces a REAL energy+force loss substantially (not accuracy)
    assert hist[-1] < 0.25 * hist[0]
```

- [ ] **Step 2: Run → FAIL** (import error, or collect only).

- [ ] **Step 3:** No new implementation — this test wires Tasks 1+2 to `build_dataset`. If it fails to reach the loss-drop, that is a real finding: report the actual `hist[0]`/`hist[-1]`, consider whether the loss is dominated by raw-energy scale (H₂ energy ≈ −1.1 Ha; the drop should still be clear on a single small system), and whether more epochs help — do NOT loosen the assertion to pass a non-learning model. Only proceed when a genuine drop is observed.

- [ ] **Step 4: Run → PASS.** `uv run pytest tests/atomistic_foundation/test_train_integration.py -v` (slow; real SCF + training). Confirm `-m "not slow"` deselects it. Record the observed `hist[0]`/`hist[-1]` in the report.

- [ ] **Step 5: Commit**

```bash
git add tests/atomistic_foundation/test_train_integration.py
git commit -m "test(af): slow real-DFT smoke test — PES model fits an H2 DFT surface"
```

---

## Self-Review

**Spec coverage:** training loop with force-matching (`train`, `create_graph=True`) → Task 1; inference `predict_energy` → Task 1; pipeline→training bridge with Ha/Bohr→Ha/Å conversion (`record_to_example`) → Task 2; synthetic deterministic machinery test → Task 1; unit-conversion test → Task 2; real-DFT "learns a PES" slow test → Task 3. ✓

**Grounding (verified during design):** force-matching `create_graph=True` double-backward trains (synthetic loss 0.730→0.062, 60 epochs); the assertion factors (0.4 synthetic, 0.25 real) sit well above the observed synthetic drop with margin.

**Honest deferrals (documented):** minibatching/dataloaders/GPU training; pretrain at scale; TS fine-tuning/Transition1x; energy per-atom/reference normalization; a production-size model; LR schedules/validation infra. The milestone claims "the machinery trains and the architecture fits a real PES", not accuracy or generalization.

**Type consistency:** `TrainExample(batch, energy, forces)` defined in `loop.py` (Task 1), produced by `record_to_example` (Task 2), consumed by `train` (Tasks 1+3); `train(model, examples, *, epochs, lr, w_energy, w_force, seed) -> list`; `record_to_batch` (adapters) reused unchanged. ✓

**Known scale caveat (surface to reviewer):** the loss is on raw energies (no normalization). For the single small H₂ system this is well-scaled; the deferral matters only at multi-system scale (noted in spec §4).
