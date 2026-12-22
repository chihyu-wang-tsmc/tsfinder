# Energy Normalization + H₂O Generalization — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add per-element reference-energy normalization so the PES model can train on real molecules (not just tiny-energy H₂), and validate that it then generalizes to held-out H₂O geometries.

**Architecture:** `train/normalize.py` computes spin-correct isolated-atom reference energies; `record_to_example` gains an optional `refs` arg that subtracts the per-structure reference (forces unchanged); a slow real-DFT test trains a normalized model on H₂O and asserts it beats a degenerate baseline on held-out energy AND force.

**Tech Stack:** Python 3.12, uv, torch, numpy, pyscf (CPU). Reuses `run_scf` (ts_finder), `build_dataset`, `record_to_batch`/`record_to_example` (Task-2 extends it), `train` loop, `PESModel`.

## Global Constraints

- Never bare `pip` — use `uv`.
- Python 3.12; tests under `tests/atomistic_foundation/`. Real-DFT+training tests are `@pytest.mark.slow` (marker registered in pyproject); default CI is `-m "not slow"`.
- **Honest reporting (binding):** reference energies are REAL isolated-atom SCFs at the correct ground-state multiplicity — the table holds only multiplicities (physics input), energies are computed, never hardcoded/guessed. `reference_energies` raises for an element not in the multiplicity table (no invented spin state). The H₂O generalization test asserts held-out energy AND force both beat a degenerate (predict-train-mean-energy, zero-force) baseline — NOT an absolute accuracy threshold, NOT train-set-only. If the model does not beat degenerate on held-out, report it as a real finding; do not loosen the assertion. `record_to_example(refs=None)` must preserve exact prior behavior (H₂ tests stay green).
- Commit trailer (both lines):
  ```
  Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01Duay6GrJXiFaUoaShv5tEc
  ```

---

### Task 1: `train/normalize.py` — spin-correct isolated-atom reference energies

**Files:**
- Create: `atomistic_foundation/train/normalize.py`
- Test: `tests/atomistic_foundation/test_normalize.py`

**Interfaces:**
- Consumes: `ts_finder.io.species.Species`, `ts_finder.method.config.MethodConfig`, `ts_finder.method.scf.run_scf`, a backend.
- Produces: `reference_energies(elements, cfg, backend) -> dict[str, float]` — isolated-atom total energy per distinct element, at its ground-state multiplicity; raises `KeyError`/`ValueError` for an unknown element. `_ATOM_GROUND_MULT` dict.

- [ ] **Step 1: Write the failing test** (real atomic SCF — mark the multi-atom one `slow` if needed; single-atom H/O SCF is fast, keep unmarked)

```python
# tests/atomistic_foundation/test_normalize.py
import pytest
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.train.normalize import reference_energies, _ATOM_GROUND_MULT


def _cfg():
    return MethodConfig(functional="pbe", basis="sto-3g", df=True)


def test_reference_energies_hydrogen_oxygen():
    refs = reference_energies(["H", "O"], _cfg(), get_backend("cpu"))
    assert set(refs) == {"H", "O"}
    # spin-correct isolated atoms, pbe/sto-3g (verified): H doublet ~-0.46, O triplet ~-73.95
    assert refs["H"] == pytest.approx(-0.4645, abs=5e-3)
    assert refs["O"] == pytest.approx(-73.9492, abs=5e-2)


def test_reference_energies_dedupes_elements():
    # repeated elements collapse to one SCF per distinct element
    refs = reference_energies(["H", "H", "O", "H"], _cfg(), get_backend("cpu"))
    assert set(refs) == {"H", "O"}


def test_reference_energies_refuses_unknown_element():
    with pytest.raises((KeyError, ValueError)):
        reference_energies(["Xx"], _cfg(), get_backend("cpu"))


def test_ground_mult_table_is_physical():
    # ground-state atomic multiplicities (physics input, not guessed at call time)
    assert _ATOM_GROUND_MULT["H"] == 2 and _ATOM_GROUND_MULT["O"] == 3
    assert _ATOM_GROUND_MULT["C"] == 3 and _ATOM_GROUND_MULT["N"] == 4
```

- [ ] **Step 2: Run → FAIL** (`uv run pytest tests/atomistic_foundation/test_normalize.py -v` → ImportError).

- [ ] **Step 3: Implement `atomistic_foundation/train/normalize.py`**

```python
"""Per-element reference (isolated-atom) energies for energy normalization.

Absolute DFT energies are dominated by atomic/core contributions (H2O ≈ -75 Ha) while the
geometry-dependent part is ≈ 0.1 Ha; training on raw energies fails. Subtracting per-element
isolated-atom reference energies leaves the small interaction energy the model should learn.
Forces are unaffected (a per-atom constant has zero gradient). The table below holds only the
ground-state atomic MULTIPLICITIES (physics); the energies themselves are computed by real SCF.
"""
from __future__ import annotations
from typing import Iterable
from ts_finder.io.species import Species
from ts_finder.method.scf import run_scf

# Ground-state atomic spin multiplicities (2S+1) for the anchor elements.
_ATOM_GROUND_MULT = {"H": 2, "C": 3, "N": 4, "O": 3, "F": 2, "Si": 3, "P": 4, "S": 3, "Cl": 2}


def reference_energies(elements: Iterable[str], cfg, backend) -> dict:
    """Isolated-atom total energy per distinct element, at its ground-state multiplicity."""
    refs = {}
    for el in dict.fromkeys(elements):          # distinct, order-preserving
        if el not in _ATOM_GROUND_MULT:
            raise KeyError(f"no ground-state multiplicity known for element {el!r}")
        atom = Species(charge=0, atoms=((el, 0.0, 0.0, 0.0),), mult=_ATOM_GROUND_MULT[el])
        res = run_scf(atom, cfg, backend)
        if not res.converged:
            raise RuntimeError(f"reference_energies: isolated-atom SCF for {el} did not converge")
        refs[el] = float(res.energy)
    return refs
```

- [ ] **Step 4: Run → PASS** (4 passed). Reference values are verified (H≈−0.4645, O≈−73.9492); if an atom SCF fails to converge, that is a real engine issue to report, not a test to loosen.

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/train/normalize.py tests/atomistic_foundation/test_normalize.py
git commit -m "feat(af): spin-correct isolated-atom reference energies for normalization"
```

---

### Task 2: reference-aware `record_to_example`

**Files:**
- Modify: `atomistic_foundation/train/data.py`
- Test: `tests/atomistic_foundation/test_train_data.py` (add a case)

**Interfaces:**
- Modify: `record_to_example(record, refs: dict | None = None) -> TrainExample` — when `refs` is None, unchanged; when given, target energy `= record.energy − sum(refs[a[0]] for a in record.atoms)`. Forces unchanged.

- [ ] **Step 1: Write the failing test** (add to `tests/atomistic_foundation/test_train_data.py`)

```python
def test_record_to_example_subtracts_reference_energy():
    from atomistic_foundation.train.data import record_to_example
    atoms = (("O", 0., 0., 0.), ("H", 0., 0., 0.96), ("H", 0.93, 0., -0.24))
    forces = np.zeros((3, 3)); forces[0, 2] = 0.05
    rec = Record(atoms=atoms, element_desc=np.zeros((3, 4)), electronic_feat=np.zeros((3, 3)),
                 energy=-75.2, forces=forces, curvature=None, level="pbe/sto-3g",
                 origin="equilibrium", tags=(), active_space=None)
    refs = {"O": -73.9, "H": -0.46}
    ex = record_to_example(rec, refs=refs)
    # target energy = total - (E_O + 2 E_H); forces unchanged (reference is a per-atom constant)
    assert ex.energy == pytest.approx(-75.2 - (-73.9 + 2 * -0.46))
    assert np.allclose(ex.forces, forces / 0.52917721)   # still Ha/Bohr -> Ha/Ang, unshifted
    # refs=None keeps the old behavior
    assert record_to_example(rec).energy == -75.2
```

- [ ] **Step 2: Run → FAIL** (`uv run pytest tests/atomistic_foundation/test_train_data.py::test_record_to_example_subtracts_reference_energy -v` → TypeError: unexpected `refs`).

- [ ] **Step 3: Implement** — update `record_to_example` in `atomistic_foundation/train/data.py`:

```python
def record_to_example(record, refs: dict | None = None) -> TrainExample:
    forces_ha_ang = np.asarray(record.forces, dtype=float) / BOHR_PER_ANGSTROM
    energy = float(record.energy)
    if refs is not None:
        energy = energy - sum(refs[a[0]] for a in record.atoms)   # per-element reference offset
    return TrainExample(batch=record_to_batch(record), energy=energy, forces=forces_ha_ang)
```

- [ ] **Step 4: Run → PASS.** `uv run pytest tests/atomistic_foundation/test_train_data.py -v` (both the new case and the original `refs=None` case pass).

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/train/data.py tests/atomistic_foundation/test_train_data.py
git commit -m "feat(af): record_to_example subtracts per-element reference energy (optional refs)"
```

---

### Task 3: slow H₂O generalization test (normalized model trains + generalizes)

**Files:**
- Test: `tests/atomistic_foundation/test_train_generalization.py`

**Interfaces:**
- Consumes: `reference_energies` (Task 1), `record_to_example(record, refs)` (Task 2), `build_dataset`, `train`, `_energy_forces_train`, `PESModel`, `Species`/`MethodConfig`/`get_backend`.

- [ ] **Step 1: Write the failing/slow test**

```python
# tests/atomistic_foundation/test_train_generalization.py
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
```

- [ ] **Step 2: Run → FAIL** (import error / collect).

- [ ] **Step 3:** No new implementation — wires Tasks 1+2 to `build_dataset` + `train`. If held-out does NOT beat degenerate, that is a real finding: report the actual held-out vs degenerate energy/force values, check the references were subtracted (normalized energy range should be ≈ 0.08 Ha, not ≈ 75), and whether more epochs help — do NOT loosen the assertion to pass a non-generalizing model.

- [ ] **Step 4: Run → PASS.** `uv run pytest tests/atomistic_foundation/test_train_generalization.py -v` (slow; real DFT dataset + references + training). Confirm `-m "not slow"` deselects it. Record the observed held-out vs degenerate energy/force in the report.

- [ ] **Step 5: Commit**

```bash
git add tests/atomistic_foundation/test_train_generalization.py
git commit -m "test(af): normalized PES model trains + generalizes on held-out H2O (slow)"
```

---

## Self-Review

**Spec coverage:** per-element isolated-atom references (`reference_energies` + multiplicity table) → Task 1; reference-aware bridge (`record_to_example(refs)`) → Task 2; H₂O train+generalize on held-out beating degenerate → Task 3. ✓

**Grounding (measured):** raw H₂O training fails (train energy-MSE 0.19); with refs (E_H≈−0.46, E_O≈−73.95) it trains (train 1e-5) and generalizes (held-out energy 1.5e-4 vs deg 1.1e-3; force 1.3e-2 vs deg 5.3e-2 → beats both). Assertion `te_e<deg_e and te_f<deg_f` has ~7.6×/4× margin.

**Honest deferrals (documented):** least-squares self-energy fit (alternative to isolated-atom refs); force weighting / energy variance scaling; multi-composition datasets (single-composition H₂O can't exercise per-element separation — noted); batching/GPU; pretrain scale; TS fine-tuning. The milestone proves normalization makes real-molecule training generalize, not production accuracy.

**Type consistency:** `reference_energies(elements, cfg, backend) -> dict[str,float]` (Task 1) → `record_to_example(record, refs)` (Task 2) → used in Task 3; `refs=None` preserves the H₂-era `record_to_example` signature (existing test_train_data + H₂ integration stay green). ✓

**Backward-compat check (surface to reviewer):** `record_to_example` gains an optional trailing `refs` arg; all existing callers (H₂ integration test, test_train_data) call it positionally without `refs`, so they are unaffected — the reviewer should confirm the H₂ tests still pass.
