# atomistic-foundation Pipeline Wiring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire the M0 pipeline end-to-end so it generates a real DFT-labeled dataset, with adapters connecting sampler→labeler→record and record→model, and honest accounting of labeling failures.

**Architecture:** Two small adapters (`species_from_sampled`, `record_to_batch`) plus a `build_dataset` driver that composes the existing M0 sampler + labeler + record, skipping-and-recording non-converged geometries. Pure reuse of `ts_finder` and M0 code — no new QM or model logic.

**Tech Stack:** Python 3.12, uv, numpy, pyscf (CPU for CI), torch (round-trip only). Reuses `ts_finder.io.species`, `ts_finder.method` (via labeler), and M0 `sampler`/`labeler`/`record`/`pes_model`.

## Global Constraints

- Never bare `pip` — use `uv` (`uv run pytest …`).
- Python 3.12; tests under `tests/atomistic_foundation/`; CPU-only (no GPU needed).
- Honest reporting: `build_dataset` records every non-converged geometry in `skipped` (origin + error message); never silently drops. No fabricated labels — Records come only from a converged `dft_label`. `species_from_sampled` raises on element mismatch, never coerces.
- Commit message trailer (both lines):
  ```
  Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01Duay6GrJXiFaUoaShv5tEc
  ```

---

### Task 1: `pipeline/adapters.py` — sampler→species and record→batch

**Files:**
- Create: `atomistic_foundation/pipeline/adapters.py`
- Test: `tests/atomistic_foundation/test_adapters.py`

**Interfaces:**
- Consumes: `ts_finder.io.species.Species` (frozen: `charge:int`, `atoms:tuple[(sym,x,y,z),…]`, `mult:int`; validates parity in `__post_init__`); `atomistic_foundation.pipeline.sampler.SampledGeom` (`atoms:tuple`, `origin:str`); `atomistic_foundation.pipeline.record.Record` (`atoms`, `element_desc`, `electronic_feat:(n,3)`, `energy`, `forces`, …); `atomistic_foundation.model.pes_model.build_batch(symbols, positions, electronic_feat) -> Batch`.
- Produces: `species_from_sampled(seed: Species, sampled: SampledGeom) -> Species`; `record_to_batch(record: Record) -> Batch`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/atomistic_foundation/test_adapters.py
import numpy as np, pytest
from ts_finder.io.species import Species
from atomistic_foundation.pipeline.sampler import SampledGeom, sample_geometries
from atomistic_foundation.pipeline.record import Record
from atomistic_foundation.pipeline.adapters import species_from_sampled, record_to_batch
from atomistic_foundation.model.pes_model import PESModel


def _h2():
    return Species(charge=0, atoms=(("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74)), mult=1)


def test_species_from_sampled_preserves_charge_mult_elements():
    seed = _h2()
    g = sample_geometries(seed, n_perturb=1, n_scan=0, seed=0)[-1]  # a perturbation
    sp = species_from_sampled(seed, g)
    assert sp.charge == seed.charge and sp.mult == seed.mult
    assert [a[0] for a in sp.atoms] == [a[0] for a in seed.atoms]
    # coordinates come from the sampled geom, not the seed
    assert [a[1:] for a in sp.atoms] == [a[1:] for a in g.atoms]


def test_species_from_sampled_radical_parity_holds():
    # CH3 radical: 6+3=9 electrons -> odd -> doublet. A coordinate variant stays a valid doublet.
    seed = Species(charge=0, mult=2,
                   atoms=(("C", 0.0, 0.0, 0.0), ("H", 1.08, 0.0, 0.0),
                          ("H", -0.54, 0.94, 0.0), ("H", -0.54, -0.94, 0.0)))
    g = sample_geometries(seed, n_perturb=1, n_scan=0, seed=1)[-1]
    sp = species_from_sampled(seed, g)   # must not raise (INV-1 preserved)
    assert sp.mult == 2


def test_species_from_sampled_rejects_element_mismatch():
    seed = _h2()
    bad = SampledGeom((("H", 0.0, 0.0, 0.0), ("He", 0.0, 0.0, 0.74)), "perturbation")
    with pytest.raises(ValueError):
        species_from_sampled(seed, bad)


def test_record_to_batch_round_trips_into_model():
    atoms = (("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74))
    rec = Record(atoms=atoms, element_desc=np.zeros((2, 4)),
                 electronic_feat=np.zeros((2, 3)), energy=-1.1,
                 forces=np.zeros((2, 3)), curvature=None,
                 level="pbe/sto-3g", origin="equilibrium", tags=(), active_space=None)
    batch = record_to_batch(rec)
    e = PESModel().energy(batch)
    assert e.numel() == 1 and np.isfinite(e.item())
```

- [ ] **Step 2: Run → FAIL** (`uv run pytest tests/atomistic_foundation/test_adapters.py -v` → ImportError).

- [ ] **Step 3: Implement `adapters.py`**

```python
"""Adapters wiring the M0 pipeline: sampled geometry -> Species, Record -> model Batch."""
from __future__ import annotations
import numpy as np
from ts_finder.io.species import Species
from .sampler import SampledGeom
from .record import Record
from ..model.pes_model import build_batch, Batch


def species_from_sampled(seed: Species, sampled: SampledGeom) -> Species:
    """A sampled geometry is a coordinate variant of `seed`: same elements, charge, mult.

    Charge/mult are inherited from the seed (the sampler only moves atoms), so INV-1 parity
    validation in Species.__post_init__ passes by construction. Raises if the sampled atoms'
    elements do not match the seed (a sampler must never change chemistry).
    """
    seed_elems = [a[0] for a in seed.atoms]
    samp_elems = [a[0] for a in sampled.atoms]
    if seed_elems != samp_elems:
        raise ValueError(f"element mismatch: seed {seed_elems} vs sampled {samp_elems}")
    return Species(charge=seed.charge, mult=seed.mult, atoms=tuple(sampled.atoms))


def record_to_batch(record: Record) -> Batch:
    """Split a labeled Record into the (symbols, positions, electronic_feat) the model wants."""
    symbols = [a[0] for a in record.atoms]
    positions = np.array([a[1:] for a in record.atoms], dtype=float)
    return build_batch(symbols, positions, np.asarray(record.electronic_feat))
```

- [ ] **Step 4: Run → PASS** (`uv run pytest tests/atomistic_foundation/test_adapters.py -v` → 4 passed).

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/pipeline/adapters.py tests/atomistic_foundation/test_adapters.py
git commit -m "feat(af): pipeline adapters (sampled->Species, Record->model Batch)"
```

---

### Task 2: `pipeline/dataset.py` — end-to-end dataset builder with honest skip-accounting

**Files:**
- Create: `atomistic_foundation/pipeline/dataset.py`
- Test: `tests/atomistic_foundation/test_dataset.py`

**Interfaces:**
- Consumes: `sampler.sample_geometries(species, n_perturb, n_scan, seed) -> list[SampledGeom]`; `adapters.species_from_sampled`; `labeler.dft_label(species, cfg, backend, origin, tags=()) -> Record` (raises `RuntimeError` on non-convergence); `ts_finder.method.config.MethodConfig`; a backend (CPU) from `ts_finder`.
- Produces: `DatasetResult(records: tuple[Record,…], skipped: tuple[tuple[str,str],…])`; `build_dataset(seed, cfg, backend, n_perturb=3, n_scan=3, seed_rng=0, tags=()) -> DatasetResult`.

**CPU backend + config (resolved):** `from ts_finder.method.backends import get_backend` then `get_backend("cpu")`; `MethodConfig(functional="pbe", basis="sto-3g", df=True)` — verbatim from `tests/atomistic_foundation/test_labeler_cpu.py`. `sample_geometries(seed, n_perturb=1, n_scan=2)` yields 4 geometries (1 equilibrium + 2 bond_scan + 1 perturbation).

- [ ] **Step 1: Write the failing tests**

```python
# tests/atomistic_foundation/test_dataset.py
import numpy as np, pytest
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig
from atomistic_foundation.pipeline import dataset as ds
from atomistic_foundation.pipeline.dataset import build_dataset, DatasetResult

# CPU backend + config: exact names from tests/atomistic_foundation/test_labeler_cpu.py
from ts_finder.method.backends import get_backend


def _h2():
    return Species(charge=0, atoms=(("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74)), mult=1)


def _cfg():
    return MethodConfig(functional="pbe", basis="sto-3g", df=True)


def test_build_dataset_real_cpu_dft():
    res = build_dataset(_h2(), _cfg(), get_backend("cpu"), n_perturb=1, n_scan=2, seed_rng=0)
    assert isinstance(res, DatasetResult)
    assert len(res.records) >= 1
    for r in res.records:
        assert np.isfinite(r.energy)
        assert r.forces.shape == (2, 3)
    assert any(r.origin == "equilibrium" for r in res.records)
    # honest accounting: everything attempted is either a record or a skip
    assert len(res.records) + len(res.skipped) == 4  # 1 equilibrium + 2 bond_scan + 1 perturb


def test_build_dataset_deterministic():
    a = build_dataset(_h2(), _cfg(), get_backend("cpu"), n_perturb=1, n_scan=2, seed_rng=7)
    b = build_dataset(_h2(), _cfg(), get_backend("cpu"), n_perturb=1, n_scan=2, seed_rng=7)
    ea = sorted(r.energy for r in a.records)
    eb = sorted(r.energy for r in b.records)
    assert ea == pytest.approx(eb)


def test_build_dataset_records_skips_without_dropping(monkeypatch):
    # Force every non-equilibrium label to fail; equilibrium succeeds -> verify skip-accounting
    # with NO real SCF (fast, no GPU/heavy CPU).
    def fake_dft_label(species, cfg, backend, origin, tags=()):
        if origin != "equilibrium":
            raise RuntimeError(f"forced non-convergence for {origin}")
        return _fake_record(species, origin)
    monkeypatch.setattr(ds, "dft_label", fake_dft_label)
    res = build_dataset(_h2(), _cfg(), backend=None, n_perturb=2, n_scan=2, seed_rng=0)
    assert len(res.records) == 1 and res.records[0].origin == "equilibrium"
    assert len(res.skipped) == 4  # 2 bond_scan + 2 perturb all forced to fail
    for origin, reason in res.skipped:
        assert origin in ("bond_scan", "perturbation") and "forced" in reason
    assert len(res.records) + len(res.skipped) == 5


def _fake_record(species, origin):
    from atomistic_foundation.pipeline.record import Record
    n = species.n_atom
    return Record(atoms=species.atoms, element_desc=np.zeros((n, 4)),
                  electronic_feat=np.zeros((n, 3)), energy=-1.0,
                  forces=np.zeros((n, 3)), curvature=None, level="pbe/sto-3g",
                  origin=origin, tags=(), active_space=None)
```

- [ ] **Step 2: Run → FAIL** (import error / not defined).

- [ ] **Step 3: Implement `dataset.py`**

```python
"""End-to-end dataset builder: sample -> DFT-label -> Record, with honest skip-accounting."""
from __future__ import annotations
from dataclasses import dataclass
from ts_finder.io.species import Species
from .sampler import sample_geometries
from .adapters import species_from_sampled
from .labeler import dft_label
from .record import Record


@dataclass(frozen=True)
class DatasetResult:
    records: tuple[Record, ...]
    skipped: tuple[tuple[str, str], ...]   # (origin, reason) for each non-converged geometry


def build_dataset(seed: Species, cfg, backend, n_perturb: int = 3, n_scan: int = 3,
                  seed_rng: int = 0, tags=()) -> DatasetResult:
    """Sample geometries from `seed`, DFT-label each; collect Records, record failures.

    A geometry whose SCF does not converge (dft_label raises RuntimeError) is recorded in
    `skipped` with its origin and the error message — never silently dropped. Deterministic
    for a fixed seed_rng.
    """
    records, skipped = [], []
    for g in sample_geometries(seed, n_perturb=n_perturb, n_scan=n_scan, seed=seed_rng):
        sp = species_from_sampled(seed, g)
        try:
            records.append(dft_label(sp, cfg, backend, origin=g.origin, tags=tags))
        except RuntimeError as e:
            skipped.append((g.origin, str(e)))
    return DatasetResult(records=tuple(records), skipped=tuple(skipped))
```

- [ ] **Step 4: Run → PASS.** Fast test (`test_build_dataset_records_skips_without_dropping`) must pass without GPU/heavy CPU:
  `uv run pytest tests/atomistic_foundation/test_dataset.py -v -m "not slow"`
  Then the real-SCF `slow` tests:
  `uv run pytest tests/atomistic_foundation/test_dataset.py -v` (H₂ sto-3g converges on CPU).

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/pipeline/dataset.py tests/atomistic_foundation/test_dataset.py
git commit -m "feat(af): end-to-end dataset builder with honest skip-accounting"
```

---

## Self-Review

**Spec coverage:** adapters (`species_from_sampled`, `record_to_batch`) → Task 1; `build_dataset` + `DatasetResult` + honest skip-accounting → Task 2; round-trip Record→model → Task 1 test; real-CPU end-to-end + determinism + skip-accounting → Task 2 tests. ✓

**Placeholder scan:** none — all imports resolved verbatim from `test_labeler_cpu.py` (`get_backend("cpu")`, `MethodConfig(functional="pbe", basis="sto-3g", df=True)`); all implementation code complete.

**Type consistency:** `Species(charge, atoms, mult)`, `SampledGeom(atoms, origin)`, `Record(atoms, element_desc, electronic_feat, energy, forces, curvature, level, origin, tags, active_space)`, `build_batch(symbols, positions, electronic_feat)`, `dft_label(species, cfg, backend, origin, tags=())` — all match the M0 code read at planning time. ✓
