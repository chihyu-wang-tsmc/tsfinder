# FIRE Geometry Minimizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a single-geometry FIRE optimizer that relaxes a molecular geometry downhill on the `PES` protocol until the max per-atom force is below tolerance.

**Architecture:** New module `atomistic_foundation/saddle/minimize.py` with `MinimizeResult` (frozen dataclass) and `fire_minimize(pes, x0, ...)`. Reuses the FIRE integration already validated inside CI-NEB (`neb.py`), stripped to a single point — no band, no spring, no tangent. Works on any `PES` (analytic / DFT / ML) via the same protocol and flat (3n,) Ångström convention.

**Tech Stack:** Python 3.12, numpy, `uv`, pytest (`@pytest.mark.slow` marker for the DFT regression).

## Global Constraints

- `uv` only — never bare `pip`.
- `converged = bool(fmax < fmax_tol)` — computed from the real force, NEVER hardcoded, NEVER loosened to make a test pass.
- `fmax` = max over per-atom (3-vector) force norms; input length must be a multiple of 3.
- Fast tests (no DFT) run in default CI; DFT tests carry `@pytest.mark.slow` (excluded by default `-m "not slow"`).
- Commit trailer ends with:
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_01Duay6GrJXiFaUoaShv5tEc`

---

### Task 1: `fire_minimize` + `MinimizeResult` + fast analytic tests

**Files:**
- Create: `atomistic_foundation/saddle/minimize.py`
- Test: `tests/atomistic_foundation/test_saddle_minimize.py`

**Interfaces:**
- Consumes: the `PES` protocol (`energy(x) -> float`, `gradient(x) -> np.ndarray`) from `atomistic_foundation/saddle/pes.py`.
- Produces:
  - `MinimizeResult(x: np.ndarray, energy: float, fmax: float, converged: bool, iterations: int)` — frozen dataclass.
  - `fire_minimize(pes, x0, *, fmax_tol=0.05, max_iter=500, dt0=0.1, dtmax=0.3) -> MinimizeResult`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/atomistic_foundation/test_saddle_minimize.py
import numpy as np
import pytest
from atomistic_foundation.saddle.minimize import fire_minimize, MinimizeResult


class _OneAtomWell:
    """Single-'atom' analytic PES: V = (x^2-1)^2 + y^2 + z^2, minimum at (1,0,0).
    Flat (3,) coordinate vector — structurally a PES; keeps the (n,3) fmax reshape valid without DFT."""

    def energy(self, x):
        x = np.asarray(x, float)
        return float((x[0] ** 2 - 1.0) ** 2 + x[1] ** 2 + x[2] ** 2)

    def gradient(self, x):
        x = np.asarray(x, float)
        return np.array([4.0 * x[0] * (x[0] ** 2 - 1.0), 2.0 * x[1], 2.0 * x[2]])


def test_relaxes_to_known_minimum():
    res = fire_minimize(_OneAtomWell(), np.array([0.7, 0.3, -0.2]), fmax_tol=1e-3)
    assert isinstance(res, MinimizeResult)
    assert res.converged is True
    assert res.fmax < 1e-3
    assert np.allclose(res.x, [1.0, 0.0, 0.0], atol=1e-3)
    assert res.energy < 1e-6            # well minimum value is 0


def test_already_converged_returns_immediately():
    res = fire_minimize(_OneAtomWell(), np.array([1.0, 0.0, 0.0]), fmax_tol=1e-3)
    assert res.converged is True
    assert res.iterations == 1          # top-of-loop check fires before any step
    assert np.allclose(res.x, [1.0, 0.0, 0.0])


def test_rejects_bad_shape():
    with pytest.raises(ValueError):
        fire_minimize(_OneAtomWell(), np.zeros((3, 1)))     # not 1-D
    with pytest.raises(ValueError):
        fire_minimize(_OneAtomWell(), np.zeros(4))          # length not a multiple of 3
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_minimize.py -v`
Expected: FAIL with `ModuleNotFoundError: atomistic_foundation.saddle.minimize`

- [ ] **Step 3: Write the implementation**

```python
# atomistic_foundation/saddle/minimize.py
"""FIRE geometry minimizer: relax a molecular geometry downhill on any PES (energy + gradient) until
the max per-atom force is below tolerance. Same FIRE integration as CI-NEB (neb.py), stripped to a
single point — no band, no spring, no tangent. FIRST-ORDER: converges to a MINIMUM, not a saddle
(climbing to a saddle is CI-NEB's job). `x` is a flat (3n,) Ångström vector (same convention as
DFTPES/MLPES/cineb); all Cartesian DOF are free (translation/rotation gradients are zero, so they do
not drift). Finds a LOCAL minimum (the basin of the initial guess) — not a global-minimum search.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .pes import PES


@dataclass(frozen=True)
class MinimizeResult:
    x: np.ndarray               # (d,) relaxed flat coordinate vector
    energy: float               # Ha at the relaxed geometry
    fmax: float                 # max per-atom force norm at the reported state
    converged: bool             # fmax < fmax_tol — NEVER hardcoded
    iterations: int


def _fmax(force_flat: np.ndarray) -> float:
    return float(np.max(np.linalg.norm(force_flat.reshape(-1, 3), axis=1)))


def fire_minimize(pes: PES, x0, *, fmax_tol: float = 0.05, max_iter: int = 500,
                  dt0: float = 0.1, dtmax: float = 0.3) -> MinimizeResult:
    """Relax `x0` to a local minimum on `pes` via FIRE. Convergence = max per-atom force < fmax_tol."""
    x = np.asarray(x0, dtype=float)
    if x.ndim != 1 or x.shape[0] % 3 != 0:
        raise ValueError(f"x0 must be a 1-D vector of length 3n; got shape {x.shape}")
    x = x.copy()
    vel = np.zeros_like(x)
    dt, a, a_start, f_inc, f_dec, f_a, Np = dt0, 0.1, 0.1, 1.1, 0.5, 0.99, 0
    fmax = float("inf")
    it = 0
    for it in range(max_iter):
        F = -pes.gradient(x)                 # force = -∇E (Ha/Å)
        fmax = _fmax(F)
        if fmax < fmax_tol:                   # checked BEFORE stepping — already-relaxed input exits
            break
        P = float(np.dot(F, vel))
        if P > 0:
            Np += 1
            vel = (1 - a) * vel + a * np.linalg.norm(vel) * (F / (np.linalg.norm(F) + 1e-12))
            if Np > 5:
                dt = min(dt * f_inc, dtmax); a *= f_a
        else:
            vel[:] = 0.0; Np = 0; dt *= f_dec; a = a_start
        vel = vel + dt * F
        x = x + dt * vel
    return MinimizeResult(x=x, energy=float(pes.energy(x)), fmax=fmax,
                          converged=bool(fmax < fmax_tol), iterations=it + 1)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_minimize.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/saddle/minimize.py tests/atomistic_foundation/test_saddle_minimize.py
git commit -m "feat: FIRE geometry minimizer (relax to a local minimum on any PES)"
```

---

### Task 2: Slow DFT regression test (grounded HCN + bad-HNC relaxation)

**Files:**
- Modify: `tests/atomistic_foundation/test_saddle_minimize.py` (append the slow test)

**Interfaces:**
- Consumes: `fire_minimize` (Task 1); `CachedDFTPES` from `atomistic_foundation/saddle/dft_pes.py`; `MethodConfig`, `get_backend`.

- [ ] **Step 1: Append the slow regression test**

```python
# appended to tests/atomistic_foundation/test_saddle_minimize.py
@pytest.mark.slow
def test_dft_relaxes_bad_hnc_guess_to_minimum():
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES

    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    be = get_backend("cpu")
    sym = ("H", "C", "N")
    # bad HNC guess: DFT fmax ~1.39 (grounded) — NOT a minimum
    x0 = np.array([1.60, 0.60, 0.0, 0.0, 0.0, 0.0, 1.15, 0.0, 0.0])
    pes = CachedDFTPES(sym, cfg, be)
    f_start = float(np.max(np.linalg.norm((-pes.gradient(x0)).reshape(-1, 3), axis=1)))
    res = fire_minimize(pes, x0, fmax_tol=0.05, max_iter=200)
    assert f_start > 1.0                 # started far from a minimum
    assert res.converged is True         # relaxed to a real minimum
    assert res.fmax < 0.05
    assert not np.allclose(res.x, x0, atol=1e-2)   # geometry actually moved
```

- [ ] **Step 2: Verify the fast suite still passes and the slow test is excluded by default**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_minimize.py -v`
Expected: 3 passed (the `@pytest.mark.slow` test is deselected by the default `-m "not slow"`).

- [ ] **Step 3: Run the slow test explicitly to confirm it passes on DFT**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_minimize.py -v -m slow`
Expected: 1 passed (grounded: bad HNC guess fmax 1.39 → 0.022, converged). ~3–6 min.

- [ ] **Step 4: Commit**

```bash
git add tests/atomistic_foundation/test_saddle_minimize.py
git commit -m "test: slow DFT regression for FIRE minimizer (bad HNC guess -> minimum)"
```
