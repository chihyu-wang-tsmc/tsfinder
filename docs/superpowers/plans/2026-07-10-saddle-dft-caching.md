# Combined Energy+Gradient Primitive + Cached DFT PES — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make DFT-driven CI-NEB tractable enough to attempt a real reaction TS: one SCF yields both energy and gradient, and a geometry cache stops re-solving the same image (and the fixed endpoints) every iteration.

**Architecture:** Refactor `gradient.py` to extract the ladder-walk (`_converged_mf`) and add `energy_and_gradient` (energy + gradient from one solve). Add `CachedDFTPES(DFTPES)` with a bounded geometry cache and a `scf_solves` counter. The real HCN→HNC TS is produced by a separate background run and recorded in `docs/results/` — NOT a CI test.

**Tech Stack:** Python 3.12, `uv`, PySCF cpu backend, numpy, pytest (`slow`).

## Global Constraints

- Dependency management: `uv` only — never bare `pip`.
- Honest reporting: `energy_and_gradient` returns energy and gradient from the SAME converged `mf`; it raises on non-convergence (same contract as `compute_gradient`) — never a fabricated value. The cache is a pure memo: a cached value is byte-identical to an uncached solve. `scf_solves` reports the REAL solve count.
- The refactor must NOT change `compute_gradient`'s observable behavior — existing `tests/ts_finder/test_gradient_cpu.py` (shape/finite, refuses-unconverged, computed-from-converged-mf) stay green UNMODIFIED.
- Heavy multi-SCF tests in `tests/atomistic_foundation/` are `@pytest.mark.slow`; the cache-logic test is fast (monkeypatched, no DFT). Existing suite stays green.
- Commit trailer ends with:
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_01Duay6GrJXiFaUoaShv5tEc`

---

### Task 1: `energy_and_gradient` primitive (refactor `gradient.py`)

**Files:**
- Modify: `ts_finder/method/gradient.py`
- Test: `tests/ts_finder/test_gradient_cpu.py` (add one test; existing tests must stay green)

**Interfaces:**
- Produces: `_converged_mf(species, cfg, backend)` (first converged mf, raises `RuntimeError` if none); `energy_and_gradient(species, cfg, backend) -> tuple[float, np.ndarray]` (energy Ha, gradient (n,3) Ha/Bohr from one solve). `compute_gradient` keeps its exact signature and behavior.

- [ ] **Step 1: Write the failing test**

Add to `tests/ts_finder/test_gradient_cpu.py`:

```python
def test_energy_and_gradient_matches_separate_calls():
    from ts_finder.method.gradient import energy_and_gradient
    from ts_finder.method.scf import run_scf
    s = ch4_ch3s()
    e, g = energy_and_gradient(s, CI, get_backend("cpu"))
    e_ref = float(run_scf(s, CI, get_backend("cpu")).energy)
    g_ref = compute_gradient(s, CI, get_backend("cpu"))
    assert abs(e - e_ref) < 1e-6
    assert np.allclose(g, g_ref, atol=1e-6)
    assert g.shape == (s.n_atom, 3)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/ts_finder/test_gradient_cpu.py::test_energy_and_gradient_matches_separate_calls -v`
Expected: FAIL — `ImportError: cannot import name 'energy_and_gradient'`.

- [ ] **Step 3: Write the implementation**

Rewrite `ts_finder/method/gradient.py`:

```python
"""Nuclear gradient (and energy) of the converged UKS/RKS+RI state."""
from __future__ import annotations
import numpy as np
from ..io.species import Species
from .config import MethodConfig
from .backends import Backend
from .robustness import build_ladder


def _converged_mf(species: Species, cfg: MethodConfig, backend: Backend):
    """Walk the robustness ladder; return the first converged mf. Raise if none converge.

    Keeping the live mf from whichever rung converges first means its convergence check and any
    property computed from it (energy, gradient) come from one single solve.
    """
    # INV-1: open-shell must be UKS (same guard run_scf enforces).
    if species.mult > 1 and cfg.uks is False:
        raise ValueError("INV-1: open-shell (mult>1) requires UKS, not RKS/RHF")
    if backend.name != "cpu":
        raise NotImplementedError("compute_gradient currently supports the cpu backend")
    ladder = build_ladder(cfg.robustness)
    converged_mf = None
    last_mf = None
    for strategy in ladder:
        mf = backend._attempt_mf(species, cfg, strategy)
        last_mf = mf
        if mf.converged:
            converged_mf = mf
            break
    mf = converged_mf if converged_mf is not None else last_mf
    if mf is None or not mf.converged:
        raise RuntimeError("cannot compute gradient: SCF did not converge")
    return mf


def compute_gradient(species: Species, cfg: MethodConfig, backend: Backend) -> np.ndarray:
    mf = _converged_mf(species, cfg, backend)
    g = mf.nuc_grad_method().kernel()
    return np.asarray(g).reshape(species.n_atom, 3)


def energy_and_gradient(species: Species, cfg: MethodConfig,
                        backend: Backend) -> tuple[float, np.ndarray]:
    """Energy (Ha) and nuclear gradient (n,3, Ha/Bohr) from ONE converged solve."""
    mf = _converged_mf(species, cfg, backend)
    g = mf.nuc_grad_method().kernel()
    return float(mf.e_tot), np.asarray(g).reshape(species.n_atom, 3)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/ts_finder/test_gradient_cpu.py -v`
Expected: PASS (4 passed — 3 existing + the new one). The existing tests confirm the refactor preserved `compute_gradient` behavior.

- [ ] **Step 5: Commit**

```bash
git add ts_finder/method/gradient.py tests/ts_finder/test_gradient_cpu.py
git commit -m "feat(method): energy_and_gradient from one solve; extract _converged_mf (DRY)"
```

---

### Task 2: `CachedDFTPES` adapter

**Files:**
- Modify: `atomistic_foundation/saddle/dft_pes.py`
- Test: `tests/atomistic_foundation/test_saddle_dft_cache.py`

**Interfaces:**
- Consumes: `DFTPES`, `_ANGSTROM_PER_BOHR` (same module); `energy_and_gradient` (Task 1).
- Produces: `CachedDFTPES(symbols, cfg, backend, *, charge=0, mult=1, max_cache=256)` — `PES` with a shared geometry cache and a public `scf_solves` counter.

- [ ] **Step 1: Write the failing tests**

Create `tests/atomistic_foundation/test_saddle_dft_cache.py`:

```python
import numpy as np
import pytest
import atomistic_foundation.saddle.dft_pes as dft_pes
from atomistic_foundation.saddle.dft_pes import CachedDFTPES, DFTPES


def test_cache_shares_one_solve_and_reuses(monkeypatch):
    # fast: no DFT — a counting stub for energy_and_gradient proves the cache's solve accounting
    calls = {"n": 0}

    def fake_eag(species, cfg, backend):
        calls["n"] += 1
        n = species.n_atom
        return -float(calls["n"]), np.full((n, 3), float(calls["n"]))   # distinct per solve

    monkeypatch.setattr(dft_pes, "energy_and_gradient", fake_eag)
    pes = CachedDFTPES(("O", "H", "H"), cfg=None, backend=None, mult=1)
    x1 = np.zeros(9)
    x2 = np.ones(9)

    e1 = pes.energy(x1)
    g1 = pes.gradient(x1)              # same geometry -> served from the SAME solve
    assert pes.scf_solves == 1
    assert e1 == -1.0
    assert np.allclose(g1, np.full(9, 1.0) / dft_pes._ANGSTROM_PER_BOHR)

    pes.energy(x2)                     # new geometry -> a second solve
    assert pes.scf_solves == 2

    pes.gradient(x1)                   # cache hit -> no new solve
    assert pes.scf_solves == 2


@pytest.mark.slow
def test_cached_matches_uncached_on_real_dft():
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    x = np.array([0.0, 0.0, 0.0, 0.62, 0.62, 0.0, -0.62, 0.62, 0.0])
    cached = CachedDFTPES(("O", "H", "H"), cfg, get_backend("cpu"), mult=1)
    plain = DFTPES(("O", "H", "H"), cfg, get_backend("cpu"), mult=1)
    assert np.allclose(cached.gradient(x), plain.gradient(x), atol=1e-8)
    assert abs(cached.energy(x) - plain.energy(x)) < 1e-8
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_dft_cache.py::test_cache_shares_one_solve_and_reuses -v`
Expected: FAIL — `ImportError: cannot import name 'CachedDFTPES'`.

- [ ] **Step 3: Write the implementation**

Add to `atomistic_foundation/saddle/dft_pes.py` — extend the imports and append the class:

```python
# add to the imports at the top:
from collections import OrderedDict
from ts_finder.method.gradient import compute_gradient, energy_and_gradient
```

```python
# append after DFTPES:
class CachedDFTPES(DFTPES):
    """DFTPES with a geometry cache: one SCF yields energy AND gradient, and repeat queries at the
    same geometry (and the NEB's fixed endpoints) cost nothing. `scf_solves` counts real solves so
    the cache's effect — and the true DFT cost — can be measured honestly.
    """

    def __init__(self, symbols, cfg, backend, *, charge: int = 0, mult: int = 1,
                 max_cache: int = 256):
        super().__init__(symbols, cfg, backend, charge=charge, mult=mult)
        self._cache: "OrderedDict[bytes, tuple[float, np.ndarray]]" = OrderedDict()
        self._max_cache = max_cache
        self.scf_solves = 0

    def _get(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        key = np.asarray(x, dtype=float).tobytes()
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return hit
        e, g = energy_and_gradient(self._species(x), self.cfg, self.backend)   # Ha, Ha/Bohr (n,3)
        val = (float(e), (np.asarray(g) / _ANGSTROM_PER_BOHR).reshape(-1))      # Ha, flat Ha/Å
        self._cache[key] = val
        self._cache.move_to_end(key)
        if len(self._cache) > self._max_cache:
            self._cache.popitem(last=False)
        self.scf_solves += 1
        return val

    def energy(self, x: np.ndarray) -> float:
        return self._get(x)[0]

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return self._get(x)[1]
```

Note: `compute_gradient` is imported only to keep the module's public surface obvious; if unused after edit, drop it — do not leave an unused import.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_dft_cache.py -v` (add `-m slow` context is not needed; the fast test runs, the slow one runs too here)
Expected: PASS (2 passed; the slow one does ~3 SCFs).

- [ ] **Step 5: Confirm fast CI excludes the slow test but keeps the cache-logic test**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_dft_cache.py -m "not slow" -v`
Expected: 1 passed (cache logic), 1 deselected (real-DFT consistency).

- [ ] **Step 6: Commit**

```bash
git add atomistic_foundation/saddle/dft_pes.py tests/atomistic_foundation/test_saddle_dft_cache.py
git commit -m "feat(saddle): CachedDFTPES shares one solve for energy+gradient, caches by geometry"
```

---

## Self-Review

- **Spec coverage:** `energy_and_gradient` + `_converged_mf` refactor (Task 1) ✓; `CachedDFTPES` with shared-solve + geometry cache + `scf_solves` (Task 2) ✓; cache-logic fast test + real-DFT consistency slow test ✓; existing gradient tests preserved (Task 1 Step 4) ✓. The recorded HCN→HNC TS result doc is produced by a separate background run AFTER this plan lands — not a plan task.
- **Placeholder scan:** none — `energy_and_gradient` and the cache are copied from the verified grounding prototype (dE=0, dG=2.9e-14).
- **Type consistency:** `energy_and_gradient` returns `(float, (n,3) np.ndarray)`; `CachedDFTPES._get` converts gradient to flat Ha/Å exactly as `DFTPES.gradient` does (`/ _ANGSTROM_PER_BOHR`, `reshape(-1)`), so cached and uncached values match (asserted in the slow test); `scf_solves` is a plain int counter.
