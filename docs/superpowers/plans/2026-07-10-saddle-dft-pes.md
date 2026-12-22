# DFT PES Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `DFTPES` adapter presenting the DFT backend's energy + gradient through the `PES` protocol, so the analytic-validated CI-NEB can operate on a real molecular surface — with the coupling's units/sign validated against finite differences.

**Architecture:** `DFTPES` fixes chemical identity (elements, charge, spin) and maps a flat (3n,) Ångström coordinate vector to a `Species`, returning `run_scf` energy (Ha) and `compute_gradient` gradient converted to Ha/Å (flat). It structurally implements the existing `PES` protocol — no change to `pes.py`/`neb.py`.

**Tech Stack:** Python 3.12, `uv`, PySCF cpu backend (`run_scf`, `compute_gradient`), numpy, pytest (`slow`).

## Global Constraints

- Dependency management: `uv` only — never bare `pip`.
- Honest reporting: the gradient is validated against finite differences, never assumed. If it does not match, that is a bug to fix, not a tolerance to loosen.
- The milestone does NOT claim to find a transition state. The integration smoke test asserts the composition RUNS and honestly reports `converged is False` for a starved run — it must not assert a TS was found.
- `energy` must propagate non-convergence: `run_scf` returns a result flagged `converged=False` (it does not raise), so `DFTPES.energy` MUST check and raise rather than return a bogus energy. `compute_gradient` already raises on non-convergence.
- The redundant-SCF cost (energy and gradient each solve independently) is documented in the module docstring, not silently accepted.
- Heavy DFT tests are `@pytest.mark.slow`; default CI runs `-m "not slow"`. Existing suite (incl. analytic CI-NEB) stays green.
- Commit trailer ends with:
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_01Duay6GrJXiFaUoaShv5tEc`

---

### Task 1: `DFTPES` adapter + correctness and integration tests

**Files:**
- Create: `atomistic_foundation/saddle/dft_pes.py`
- Test: `tests/atomistic_foundation/test_saddle_dft_pes.py`

**Interfaces:**
- Consumes: `run_scf(species, cfg, backend) -> ScfResult` (`.energy`, `.converged`); `compute_gradient(species, cfg, backend) -> np.ndarray` (n,3) Ha/Bohr, raises on non-convergence; `Species(charge, atoms, mult)` with `atoms` a tuple of `(element, x, y, z)`; the `PES` protocol and `cineb`/`NEBResult` from the saddle package.
- Produces: `DFTPES(symbols, cfg, backend, *, charge=0, mult=1)` with `energy(x)->float` (Ha) and `gradient(x)->np.ndarray` (flat Ha/Å).

- [ ] **Step 1: Write the failing tests**

Create `tests/atomistic_foundation/test_saddle_dft_pes.py`:

```python
import numpy as np
import pytest
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.saddle.dft_pes import DFTPES
from atomistic_foundation.saddle.neb import cineb

_CFG = MethodConfig(functional="pbe", basis="sto-3g", df=True)
# displaced-from-equilibrium H2O (O at origin, two H) -> nonzero gradient, meaningful FD check
_H2O = np.array([0.0, 0.0, 0.0, 0.62, 0.62, 0.0, -0.62, 0.62, 0.0])


@pytest.mark.slow
def test_dft_pes_gradient_matches_finite_difference():
    pes = DFTPES(("O", "H", "H"), _CFG, get_backend("cpu"), mult=1)
    g = pes.gradient(_H2O)
    h = 1e-3
    g_fd = np.zeros_like(_H2O)
    for i in range(len(_H2O)):
        xp = _H2O.copy(); xp[i] += h
        xm = _H2O.copy(); xm[i] -= h
        g_fd[i] = (pes.energy(xp) - pes.energy(xm)) / (2 * h)
    assert np.linalg.norm(g) > 0.1                 # nonzero -> the match is meaningful (grounded 0.81)
    assert np.allclose(g, g_fd, atol=2e-3)         # grounded max diff 1.08e-5


@pytest.mark.slow
def test_cineb_runs_on_dft_pes_and_reports_honest_nonconvergence():
    pes = DFTPES(("O", "H", "H"), _CFG, get_backend("cpu"), mult=1)
    # two nearby H2O geometries; a starved NEB must RUN end-to-end on the real DFT surface and
    # honestly NOT claim convergence (this milestone does not claim to find a TS).
    r0 = np.array([0.0, 0.0, 0.0, 0.60, 0.62, 0.0, -0.60, 0.62, 0.0])
    r1 = np.array([0.0, 0.0, 0.0, 0.64, 0.58, 0.0, -0.64, 0.58, 0.0])
    res = cineb(pes, r0, r1, n_images=5, max_iter=2, climb_after=100)
    assert res.band.shape == (5, 6)
    assert np.isfinite(res.ts_energy)              # a real DFT energy flowed through cineb
    assert res.converged is False                  # starved -> honest non-convergence
    assert res.iterations == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_dft_pes.py -v -m slow`
Expected: FAIL — `ModuleNotFoundError: No module named 'atomistic_foundation.saddle.dft_pes'`.

- [ ] **Step 3: Write the implementation**

Create `atomistic_foundation/saddle/dft_pes.py`:

```python
"""DFT PES adapter: presents the quantum-chemistry backend's energy + gradient through the PES
protocol so the analytic-validated CI-NEB can operate on a real molecular surface.

Fixed chemical identity (elements, charge, spin); the saddle search varies only geometry. Coordinates
are a flat (3n,) Ångström vector; energy is Ha, gradient is Ha/Ångström. NOTE: energy() and gradient()
each run an INDEPENDENT SCF — a combined energy+gradient primitive and geometry caching are deferred
to the real-reaction milestone, where NEB cost (thousands of SCFs) actually bites.
"""
from __future__ import annotations
from typing import Sequence
import numpy as np
from ts_finder.io.species import Species
from ts_finder.method.scf import run_scf
from ts_finder.method.gradient import compute_gradient

_BOHR_PER_ANGSTROM = 0.52917721   # repo convention (train/data.py): Ha/Bohr / this = Ha/Ångström


class DFTPES:
    """PES protocol over a DFT backend. `x` is a flat (3n,) Ångström coordinate vector."""

    def __init__(self, symbols: Sequence[str], cfg, backend, *, charge: int = 0, mult: int = 1):
        self.symbols = tuple(symbols)
        self.cfg = cfg
        self.backend = backend
        self.charge = charge
        self.mult = mult

    def _species(self, x: np.ndarray) -> Species:
        pos = np.asarray(x, dtype=float).reshape(len(self.symbols), 3)
        atoms = tuple((s, float(p[0]), float(p[1]), float(p[2]))
                      for s, p in zip(self.symbols, pos))
        return Species(self.charge, atoms, self.mult)

    def energy(self, x: np.ndarray) -> float:
        res = run_scf(self._species(x), self.cfg, self.backend)
        if not res.converged:                       # run_scf does NOT raise — flag honestly here
            raise RuntimeError("DFTPES.energy: SCF did not converge at the requested geometry")
        return float(res.energy)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        g = compute_gradient(self._species(x), self.cfg, self.backend)   # (n,3) Ha/Bohr; raises if n/c
        return (np.asarray(g) / _BOHR_PER_ANGSTROM).reshape(-1)          # flat Ha/Ångström
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_dft_pes.py -v -m slow`
Expected: PASS (2 passed, ~1–3 min: ~19 SCFs for the FD gradient check + ~16 for the smoke NEB). If the gradient assertion FAILS, that is a real units/sign bug — STOP and fix, do not loosen the tolerance.

- [ ] **Step 5: Confirm default (fast) CI excludes the slow tests**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_dft_pes.py -m "not slow" -v`
Expected: 2 deselected, 0 failures.

- [ ] **Step 6: Commit**

```bash
git add atomistic_foundation/saddle/dft_pes.py tests/atomistic_foundation/test_saddle_dft_pes.py
git commit -m "feat(saddle): DFTPES adapter; gradient matches finite-diff to 1e-5 (CI-NEB on real DFT)"
```

---

## Self-Review

- **Spec coverage:** `DFTPES` with `energy`/`gradient` over the PES protocol ✓; gradient-vs-finite-difference correctness test ✓; integration smoke (cineb on DFTPES, honest non-convergence) ✓; energy raises on non-convergence ✓; redundant-SCF cost documented in the module docstring ✓; slow-marked ✓.
- **Placeholder scan:** none — the adapter and FD check are copied from the verified grounding script (max diff 1.08e-5); the smoke assertions are structural (shape, finite, converged False, iterations).
- **Type consistency:** `DFTPES.energy`/`gradient` signatures match the `PES` protocol (`energy(x)->float`, `gradient(x)->np.ndarray` on a flat vector); `_species` builds `Species(charge, atoms, mult)` with `(element, x, y, z)` atoms as the constructor requires; `cineb(pes, r0, r1, n_images=, max_iter=, climb_after=)` matches the milestone-1 signature; `NEBResult.band/ts_energy/converged/iterations` used as defined.
