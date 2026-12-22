# ML PES Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An `MLPES` adapter presenting a trained `PESModel`'s energy + autodiff gradient through the `PES` protocol with NO per-geometry SCF, so the analytic-validated CI-NEB can run on a learned surface.

**Architecture:** `MLPES` fixes chemical identity (`symbols`), maps a flat (3n,) Ångström vector to a model `Batch` (L2 from symbols + L3 = zeros by default), and returns `model.energy` (float) and `-model.energy_forces()[1]` (gradient, flat Ha/Å). It structurally implements the existing `PES` protocol — no change to `pes.py`/`neb.py`. No backend, no SCF.

**Tech Stack:** Python 3.12, `uv`, PyTorch autodiff, e3nn `PESModel`, numpy, pytest (all fast — no DFT).

## Global Constraints

- Dependency management: `uv` only — never bare `pip`.
- Honest reporting: gradient validated against finite differences, never assumed. The milestone delivers a CORRECT, SCF-free adapter — it does NOT claim the learned surface is accurate; integration tests assert only that the composition RUNS and returns finite values, never that a correct TS was found.
- L3 defaults to zeros (grounded droppable on closed-shell); a passed `electronic_feat` must be honored (it changes the energy — the test proves it is wired).
- All tests are fast (no DFT/backend/SCF) — no `@pytest.mark.slow`. Existing suite stays green.
- Commit trailer ends with:
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_01Duay6GrJXiFaUoaShv5tEc`

---

### Task 1: `MLPES` adapter

**Files:**
- Create: `atomistic_foundation/saddle/ml_pes.py`
- Test: `tests/atomistic_foundation/test_saddle_ml_pes.py`

**Interfaces:**
- Consumes: `PESModel` with `.energy(batch) -> tensor` and `.energy_forces(batch) -> (energy, forces=-∇E Ha/Å)`; `build_batch(symbols, positions, electronic_feat) -> Batch` (all from `atomistic_foundation/model/pes_model.py`); the `PES` protocol and `cineb`/`NEBResult`.
- Produces: `MLPES(model, symbols, *, electronic_feat=None)` with `energy(x)->float` and `gradient(x)->np.ndarray` (flat Ha/Å). Default L3 is zeros; no backend/SCF.

- [ ] **Step 1: Write the failing tests**

Create `tests/atomistic_foundation/test_saddle_ml_pes.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_ml_pes.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'atomistic_foundation.saddle.ml_pes'`.

- [ ] **Step 3: Write the implementation**

Create `atomistic_foundation/saddle/ml_pes.py`:

```python
"""ML PES adapter: presents a trained PESModel's energy + autodiff gradient through the PES protocol
so the analytic-validated CI-NEB can run on a LEARNED surface — with NO per-geometry SCF.

Fixed chemical identity (elements); `x` is a flat (3n,) Ångström coordinate vector (same convention as
DFTPES). Energy is the model's (reference-subtracted) scalar; gradient is −forces = ∇E (Ha/Å) via
autodiff. L3 electronic features default to zeros: grounded signal-free on closed-shell geometries
(so no SCF is needed); a caller may pass a fixed (n,3) L3, but per-geometry L3 (which needs an SCF) is
deliberately out of scope — avoiding the SCF is the point.
"""
from __future__ import annotations
from typing import Sequence
import numpy as np
from ..model.pes_model import PESModel, build_batch


class MLPES:
    """PES protocol over a trained PESModel. `x` is a flat (3n,) Ångström coordinate vector."""

    def __init__(self, model: PESModel, symbols: Sequence[str], *, electronic_feat=None):
        self.model = model
        self.symbols = tuple(symbols)
        self._feat = None if electronic_feat is None else np.asarray(electronic_feat, dtype=float)

    def _batch(self, x: np.ndarray):
        n = len(self.symbols)
        pos = np.asarray(x, dtype=float).reshape(n, 3)
        feat = self._feat if self._feat is not None else np.zeros((n, 3))
        return build_batch(self.symbols, pos, feat)

    def energy(self, x: np.ndarray) -> float:
        return float(self.model.energy(self._batch(x)).detach())

    def gradient(self, x: np.ndarray) -> np.ndarray:
        _, forces = self.model.energy_forces(self._batch(x))   # forces = -∇E (Ha/Å)
        return (-forces).detach().numpy().reshape(-1)          # gradient = ∇E, flat Ha/Å
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_ml_pes.py -v`
Expected: PASS (3 passed, fast — no DFT). If the gradient assertion FAILS, that is a real autodiff/units/sign bug — STOP and fix, do not loosen the tolerance.

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/saddle/ml_pes.py tests/atomistic_foundation/test_saddle_ml_pes.py
git commit -m "feat(saddle): MLPES adapter — learned surface as a PES, no SCF (CI-NEB on ML)"
```

---

## Self-Review

- **Spec coverage:** `MLPES` energy/gradient over the PES protocol, no SCF (Task 1) ✓; gradient-vs-finite-difference correctness ✓; SCF-free + L3-optional (default zeros, honors passed feat) ✓; CI-NEB integration returning finite values without a correctness claim ✓; all fast (no DFT) ✓.
- **Placeholder scan:** none — the adapter and FD check are copied from the verified grounding script (max diff 8.6e-10).
- **Type consistency:** `MLPES.energy/gradient` match the `PES` protocol (`energy(x)->float`, `gradient(x)->np.ndarray` on a flat vector); `build_batch(symbols, positions, electronic_feat)` matches the model's signature; `energy_forces` returns `(energy, forces=-∇E)` so `-forces` is the gradient in Ha/Å; `cineb(pes, r0, r1, n_images=, max_iter=, climb_after=)` and `NEBResult.band/ts_energy` used as defined.
