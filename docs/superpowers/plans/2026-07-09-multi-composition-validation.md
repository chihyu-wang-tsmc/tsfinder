# Multi-Composition Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove per-element normalization lets one PESModel train jointly across different compositions and generalize — including to a composition (and unique heavy element) never seen in training.

**Architecture:** A thin `build_multi_dataset` helper pools named seed molecules into one composition-labeled dataset by reusing the existing `build_dataset` (no new DFT logic). Two `slow` real-DFT tests then encode the two grounded results: mixed-held-out generalization (with a raw-fails-on-force contrast) and leave-one-composition-out transfer. Both consume a single module-scoped fixture that builds the 3-composition dataset once.

**Tech Stack:** Python 3.12, `uv`, PySCF/GPU4PySCF (cpu backend here), e3nn PESModel, PyTorch autodiff, pytest (`slow` marker).

## Global Constraints

- Dependency management: `uv` only — never bare `pip`.
- Honest reporting: every generalization claim is HELD-OUT vs a degenerate (predict-train-mean-energy, zero-force) baseline. NO absolute-accuracy thresholds. If a claim fails, report it — do not loosen the assertion or drop a composition.
- The raw-training contrast is asserted on FORCE only. Raw's energy "win" over degenerate is an artifact of the ~35 Ha composition spread inflating the degenerate baseline, not a fit — document this in the test, assert `raw_force_mse >= degenerate_force_mse`.
- Reference energies are real isolated-atom SCFs at the correct multiplicity (existing `reference_energies`) — never guessed or hardcoded.
- Heavy real-DFT+training tests are `@pytest.mark.slow` (registered in pyproject); default CI runs `-m "not slow"`.
- Existing H₂ and H₂O training tests must stay green.
- Commit trailer ends with:
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_01Duay6GrJXiFaUoaShv5tEc`

---

### Task 1: `build_multi_dataset` — composition-labeled pooled dataset

**Files:**
- Create: `atomistic_foundation/pipeline/multi_dataset.py`
- Test: `tests/atomistic_foundation/test_multi_dataset.py`

**Interfaces:**
- Consumes: `build_dataset(seed, cfg, backend, *, n_perturb, n_scan, seed_rng) -> DatasetResult` and `DatasetResult(records, skipped)` from `atomistic_foundation/pipeline/dataset.py`; `Record` from `atomistic_foundation/pipeline/record.py`.
- Produces: `MultiDatasetResult(records: tuple[Record,...], composition: tuple[str,...], skipped: tuple[tuple[str,str],...])` and `build_multi_dataset(seeds: dict[str, Species], cfg, backend, *, n_perturb=3, n_scan=3, seed_rng=0) -> MultiDatasetResult`. `composition[i]` is the seed name of `records[i]`. `skipped` entries are `(f"{name}::{origin}", reason)`.

- [ ] **Step 1: Write the failing test**

Create `tests/atomistic_foundation/test_multi_dataset.py`. This is a FAST unit test — it monkeypatches `build_dataset` so no DFT runs; it verifies only the pooling/labeling/skip-aggregation logic.

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/atomistic_foundation/test_multi_dataset.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'atomistic_foundation.pipeline.multi_dataset'`.

- [ ] **Step 3: Write minimal implementation**

Create `atomistic_foundation/pipeline/multi_dataset.py`:

```python
"""Pool several seed molecules into one composition-labeled dataset for multi-composition training.

A thin composition over `build_dataset`: no new DFT logic. The per-record composition labels are what
make leave-one-composition-out splitting possible and carry forward to the pretrain campaign. Skips
are aggregated across seeds (composition-tagged), never silently dropped.
"""
from __future__ import annotations
from dataclasses import dataclass
from ts_finder.io.species import Species
from .dataset import build_dataset
from .record import Record


@dataclass(frozen=True)
class MultiDatasetResult:
    records: tuple[Record, ...]
    composition: tuple[str, ...]           # composition name per record, parallel to `records`
    skipped: tuple[tuple[str, str], ...]   # (f"{composition}::{origin}", reason)


def build_multi_dataset(seeds: dict[str, Species], cfg, backend, *,
                        n_perturb: int = 3, n_scan: int = 3, seed_rng: int = 0) -> MultiDatasetResult:
    """Build a DFT-labeled dataset for each named seed and concatenate, tagging composition."""
    records, composition, skipped = [], [], []
    for name, seed in seeds.items():
        res = build_dataset(seed, cfg, backend, n_perturb=n_perturb, n_scan=n_scan, seed_rng=seed_rng)
        for r in res.records:
            records.append(r)
            composition.append(name)
        for origin, reason in res.skipped:
            skipped.append((f"{name}::{origin}", reason))
    return MultiDatasetResult(records=tuple(records), composition=tuple(composition),
                              skipped=tuple(skipped))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/atomistic_foundation/test_multi_dataset.py -v`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/pipeline/multi_dataset.py tests/atomistic_foundation/test_multi_dataset.py
git commit -m "feat(af): build_multi_dataset pools seeds into composition-labeled dataset"
```

---

### Task 2: Multi-composition generalization + raw-fails contrast (slow)

**Files:**
- Create: `tests/atomistic_foundation/test_multi_composition.py`

**Interfaces:**
- Consumes: `build_multi_dataset` + `MultiDatasetResult` (Task 1); `reference_energies(elements, cfg, backend)`; `record_to_example(record, refs=None)`; `train(model, examples, *, epochs, lr, seed)`; `_energy_forces_train(model, batch) -> (energy_tensor, forces_tensor)`; `PESModel`.
- Produces: the module-scoped `multicomp` fixture and helpers `_eval`, `_degenerate`, `_train_eval` reused by Task 3 (same file).

- [ ] **Step 1: Write the failing test**

Create `tests/atomistic_foundation/test_multi_composition.py`:

```python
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
        fm += float(((fp - torch.tensor(np.asarray(ex.forces))) ** 2).mean())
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
```

- [ ] **Step 2: Run test to verify it fails (before Task 1 exists it would import-error; here confirm it RUNS and passes on real DFT)**

Run: `uv run pytest tests/atomistic_foundation/test_multi_composition.py::test_multi_composition_generalizes_and_raw_fails -v -m slow`
Expected: PASS (~15–25 min: one shared 3-composition build + two 120-epoch trainings). This test encodes an already-grounded result, so it should pass on first correct implementation. If the normalized assertions FAIL, that is a real finding — STOP and report, do not loosen.

- [ ] **Step 3: (no separate implementation — the deliverable is the test; Task 1 provides `build_multi_dataset`)**

The test consumes only already-implemented production code. No new non-test code in this task.

- [ ] **Step 4: Confirm default (fast) CI does not pick up the slow test**

Run: `uv run pytest tests/atomistic_foundation/test_multi_composition.py -m "not slow" -v`
Expected: `1 deselected` (or no tests collected/run), 0 failures.

- [ ] **Step 5: Commit**

```bash
git add tests/atomistic_foundation/test_multi_composition.py
git commit -m "test(af): multi-composition normalized training generalizes; raw fails on force (slow)"
```

---

### Task 3: Leave-one-composition-out transfer (slow)

**Files:**
- Modify: `tests/atomistic_foundation/test_multi_composition.py` (add one test function; reuse the fixture + helpers from Task 2)

**Interfaces:**
- Consumes: the `multicomp` fixture, `_degenerate`, `_train_eval` (Task 2); `record_to_example`; `res.composition` labels (Task 1).
- Produces: nothing new (final validation test).

- [ ] **Step 1: Write the failing test**

Append to `tests/atomistic_foundation/test_multi_composition.py`:

```python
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
```

- [ ] **Step 2: Run the test**

Run: `uv run pytest tests/atomistic_foundation/test_multi_composition.py::test_leave_one_composition_out_transfers -v -m slow`
Expected: PASS (~15–25 min: three 120-epoch trainings; dataset build reused from the module fixture). If any held-out composition does NOT beat degenerate on both energy and force, that is a real finding — STOP and report, do not loosen or drop the composition.

- [ ] **Step 3: Run the whole slow file together (fixture built once for both tests)**

Run: `uv run pytest tests/atomistic_foundation/test_multi_composition.py -v -m slow`
Expected: `2 passed`. Confirms the module-scoped fixture builds the dataset a single time and both tests consume it.

- [ ] **Step 4: Commit**

```bash
git add tests/atomistic_foundation/test_multi_composition.py
git commit -m "test(af): leave-one-composition-out transfer beats degenerate on energy+force (slow)"
```

---

## Self-Review

- **Spec coverage:** `build_multi_dataset` + labels (Task 1) ✓; Exp A generalization + raw-fails-on-force contrast (Task 2) ✓; Exp B leave-one-composition-out transfer (Task 3) ✓; module-scoped shared fixture (Task 2, reused Task 3) ✓; honest-reporting rules embedded in each assertion + comment ✓.
- **Placeholder scan:** none — all code is complete and copied from the verified grounding script.
- **Type consistency:** `MultiDatasetResult.composition` (Task 1) is consumed by name in Task 3's `zip(res.records, res.composition)`; `_degenerate`/`_train_eval`/`_eval` signatures defined in Task 2 and used unchanged in Task 3; `record_to_example(r, refs=refs)` matches the existing signature.
