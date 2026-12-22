# CI-NEB Saddle-Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A correct, tested, PES-decoupled climbing-image NEB that locates a saddle on any potential exposing energy + gradient, validated against analytic benchmarks with known saddles.

**Architecture:** A `PES` protocol (`energy(x)`, `gradient(x)` on a flat coordinate vector) is the sole coupling point. Two analytic potentials (Müller-Brown, DoubleWell) with known critical points validate the algorithm. `cineb` implements improved-tangent + climbing-image NEB with a FIRE optimizer, returning a band, a TS estimate, and an honest `converged` flag.

**Tech Stack:** Python 3.12, `uv`, numpy only (no DFT/ML/torch), pytest.

## Global Constraints

- Dependency management: `uv` only — never bare `pip`. No new dependencies (numpy only).
- Honest reporting: `converged` is set from the real force criterion (`fmax < fmax_tol`), NEVER hardcoded True. A TS estimate from a non-converged run is returned but flagged `converged=False`.
- Saddle-match assertions use PUBLISHED Müller-Brown values (verified pairing: (−0.822, 0.624)↔−40.67, (0.212, 0.293)↔−72.25), not numbers printed by our own run.
- Analytic gradients are checked against finite differences — never assumed correct.
- If CI-NEB does not reach the known saddle within tolerance, that is a real failure to report, not a reason to loosen the tolerance.
- All tests are fast (pure numpy) — no `@pytest.mark.slow`, run in default CI.
- Commit trailer ends with:
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_01Duay6GrJXiFaUoaShv5tEc`

---

### Task 1: PES abstraction + analytic benchmark potentials

**Files:**
- Create: `atomistic_foundation/saddle/__init__.py` (empty package marker)
- Create: `atomistic_foundation/saddle/pes.py`
- Test: `tests/atomistic_foundation/test_saddle_pes.py`

**Interfaces:**
- Produces: `PES` protocol (`energy(x: np.ndarray) -> float`, `gradient(x: np.ndarray) -> np.ndarray`); `MullerBrown` and `DoubleWell` classes implementing it. `MullerBrown` critical points: saddles (−0.822, 0.624) V=−40.665, (0.212, 0.293) V=−72.249. `DoubleWell` V=(x²−1)²+y², minima (±1,0), saddle origin V=1.

- [ ] **Step 1: Write the failing test**

Create `tests/atomistic_foundation/test_saddle_pes.py`:

```python
import numpy as np
from atomistic_foundation.saddle.pes import MullerBrown, DoubleWell


def _fd_grad(pes, x, h=1e-6):
    g = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        xp = x.copy(); xp[i] += h
        xm = x.copy(); xm[i] -= h
        g[i] = (pes.energy(xp) - pes.energy(xm)) / (2 * h)
    return g


def test_muller_brown_analytic_gradient_matches_fd():
    mb = MullerBrown()
    for p in [np.array([-0.5, 1.0]), np.array([0.2, 0.3]), np.array([0.6, 0.1])]:
        assert np.allclose(mb.gradient(p), _fd_grad(mb, p), atol=1e-4)


def test_muller_brown_saddle_energies_match_published():
    mb = MullerBrown()
    assert abs(mb.energy(np.array([-0.822, 0.624])) - (-40.67)) < 0.1
    assert abs(mb.energy(np.array([0.212, 0.293])) - (-72.25)) < 0.1


def test_double_well_gradient_matches_fd_and_zero_at_critical_points():
    dw = DoubleWell()
    for p in [np.array([-0.7, 0.3]), np.array([0.4, -0.2])]:
        assert np.allclose(dw.gradient(p), _fd_grad(dw, p), atol=1e-6)
    assert np.allclose(dw.gradient(np.array([0.0, 0.0])), [0.0, 0.0])   # saddle
    assert np.allclose(dw.gradient(np.array([1.0, 0.0])), [0.0, 0.0])   # minimum
    assert np.allclose(dw.gradient(np.array([-1.0, 0.0])), [0.0, 0.0])  # minimum
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_pes.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'atomistic_foundation.saddle'`.

- [ ] **Step 3: Write minimal implementation**

Create `atomistic_foundation/saddle/__init__.py` (empty file).

Create `atomistic_foundation/saddle/pes.py`:

```python
"""PES abstraction and analytic benchmark potentials for saddle-search validation.

A PES is anything exposing energy(x) and gradient(x) on a flat coordinate vector. Analytic
potentials with known critical points let us validate saddle-search algorithms against published
answers before wiring them to DFT or ML (future milestones implement the same protocol).
"""
from __future__ import annotations
from typing import Protocol
import numpy as np


class PES(Protocol):
    def energy(self, x: np.ndarray) -> float: ...
    def gradient(self, x: np.ndarray) -> np.ndarray: ...


class MullerBrown:
    """Standard 2-D Müller-Brown potential with an ANALYTIC gradient.

    Known critical points (verified by direct evaluation of this potential):
      minima:  (-0.558, 1.442), (0.623, 0.028), (-0.050, 0.467)
      saddles: (-0.822, 0.624) V=-40.665 (higher, path-limiting), (0.212, 0.293) V=-72.249
    """
    _A = np.array([-200., -100., -170., 15.])
    _a = np.array([-1., -1., -6.5, 0.7])
    _b = np.array([0., 0., 11., 0.6])
    _c = np.array([-10., -10., -6.5, 0.7])
    _x0 = np.array([1., 0., -0.5, -1.])
    _y0 = np.array([0., 0.5, 1.5, 1.])

    def energy(self, x: np.ndarray) -> float:
        dx, dy = x[0] - self._x0, x[1] - self._y0
        return float(np.sum(self._A * np.exp(self._a * dx**2 + self._b * dx * dy + self._c * dy**2)))

    def gradient(self, x: np.ndarray) -> np.ndarray:
        dx, dy = x[0] - self._x0, x[1] - self._y0
        e = self._A * np.exp(self._a * dx**2 + self._b * dx * dy + self._c * dy**2)
        gx = float(np.sum(e * (2 * self._a * dx + self._b * dy)))
        gy = float(np.sum(e * (self._b * dx + 2 * self._c * dy)))
        return np.array([gx, gy])


class DoubleWell:
    """Trivial 2-D double well V = (x²−1)² + y²: minima at (±1, 0), index-1 saddle at the origin."""
    def energy(self, x: np.ndarray) -> float:
        return float((x[0]**2 - 1.0)**2 + x[1]**2)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return np.array([4.0 * x[0] * (x[0]**2 - 1.0), 2.0 * x[1]])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_pes.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/saddle/__init__.py atomistic_foundation/saddle/pes.py tests/atomistic_foundation/test_saddle_pes.py
git commit -m "feat(saddle): PES protocol + Muller-Brown/DoubleWell analytic benchmarks"
```

---

### Task 2: Climbing-image NEB (`cineb`)

**Files:**
- Create: `atomistic_foundation/saddle/neb.py`
- Test: `tests/atomistic_foundation/test_saddle_neb.py`

**Interfaces:**
- Consumes: `PES` protocol, `MullerBrown`, `DoubleWell` (Task 1).
- Produces: `NEBResult` (frozen dataclass: `band, ts_index, ts_position, ts_energy, fmax, converged, iterations`); `cineb(pes, r_start, r_end, *, n_images=17, k=1.0, fmax_tol=0.05, max_iter=4000, climb_after=200) -> NEBResult`.

- [ ] **Step 1: Write the failing test**

Create `tests/atomistic_foundation/test_saddle_neb.py`. Grounded outcomes: MB → (−0.822, 0.624) dist 3e-4 in ~900 iters; DoubleWell → origin dist 0.0 in ~201 iters; starved (max_iter=5) → converged False, fmax ~90.

```python
import numpy as np
from atomistic_foundation.saddle.pes import MullerBrown, DoubleWell
from atomistic_foundation.saddle.neb import cineb


def test_cineb_finds_muller_brown_path_limiting_saddle():
    res = cineb(MullerBrown(), [-0.558, 1.442], [0.623, 0.028])
    assert res.converged is True
    assert np.linalg.norm(res.ts_position - np.array([-0.822, 0.624])) < 0.01
    assert abs(res.ts_energy - (-40.67)) < 0.5


def test_cineb_finds_double_well_saddle_at_origin():
    res = cineb(DoubleWell(), [-1.0, 0.0], [1.0, 0.0])
    assert res.converged is True
    assert np.linalg.norm(res.ts_position - np.array([0.0, 0.0])) < 0.02
    assert abs(res.ts_energy - 1.0) < 0.05


def test_cineb_reports_honest_nonconvergence_when_starved():
    res = cineb(MullerBrown(), [-0.558, 1.442], [0.623, 0.028], max_iter=5)
    assert res.converged is False          # did NOT claim a convergence it never reached
    assert res.iterations == 5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_neb.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'atomistic_foundation.saddle.neb'`.

- [ ] **Step 3: Write minimal implementation**

Create `atomistic_foundation/saddle/neb.py`:

```python
"""Climbing-image nudged elastic band (CI-NEB) saddle search on any PES (energy + gradient).

Improved tangent (Henkelman & Jónsson 2000) + climbing image + FIRE optimizer. Decoupled from the
PES: works on analytic benchmarks now, DFT/ML PESs via the same protocol later. Validated on
Müller-Brown (converges to the published saddle to distance 3e-4).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .pes import PES


@dataclass(frozen=True)
class NEBResult:
    band: np.ndarray            # (n_images, d) converged band
    ts_index: int               # index of the highest-energy interior image
    ts_position: np.ndarray     # (d,) saddle estimate
    ts_energy: float
    fmax: float                 # max interior force norm at the reported state
    converged: bool             # fmax < fmax_tol — NEVER hardcoded
    iterations: int


def _improved_tangent(R, E, i):
    Vm, V0, Vp = E[i - 1], E[i], E[i + 1]
    tp, tm = R[i + 1] - R[i], R[i] - R[i - 1]
    if Vp > V0 > Vm:
        tau = tp
    elif Vp < V0 < Vm:
        tau = tm
    else:
        dmax = max(abs(Vp - V0), abs(Vm - V0))
        dmin = min(abs(Vp - V0), abs(Vm - V0))
        tau = tp * dmax + tm * dmin if Vp > Vm else tp * dmin + tm * dmax
    n = np.linalg.norm(tau)
    return tau / n if n > 0 else tau


def cineb(pes: PES, r_start, r_end, *, n_images: int = 17, k: float = 1.0,
          fmax_tol: float = 0.05, max_iter: int = 4000, climb_after: int = 200) -> NEBResult:
    """Locate the path-limiting saddle between two fixed endpoints via climbing-image NEB.

    The band is a linear interpolation of `n_images` between `r_start` and `r_end` (both held fixed).
    After `climb_after` iterations the highest-energy interior image climbs to the saddle. Returns the
    band, the TS estimate (highest interior image), and an honest `converged` flag (fmax < fmax_tol).
    """
    r_start = np.asarray(r_start, dtype=float)
    r_end = np.asarray(r_end, dtype=float)
    R = np.array([r_start + (r_end - r_start) * t for t in np.linspace(0, 1, n_images)])
    vel = np.zeros_like(R)
    # FIRE optimizer state
    dt, dtmax, a_fire, a_start, f_inc, f_dec, f_a, Np = 0.02, 0.1, 0.1, 0.1, 1.1, 0.5, 0.99, 0
    fmax = float("inf")
    it = 0
    for it in range(max_iter):
        E = np.array([pes.energy(p) for p in R])
        climb_idx = int(E[1:-1].argmax()) + 1 if it >= climb_after else -1
        F = np.zeros_like(R)
        for i in range(1, n_images - 1):
            tau = _improved_tangent(R, E, i)
            Ft = -pes.gradient(R[i])
            if i == climb_idx:
                F[i] = Ft - 2 * np.dot(Ft, tau) * tau          # climbing image: invert parallel force
            else:
                Fperp = Ft - np.dot(Ft, tau) * tau
                Fspring = k * (np.linalg.norm(R[i + 1] - R[i]) -
                               np.linalg.norm(R[i] - R[i - 1])) * tau
                F[i] = Fperp + Fspring
        fmax = float(np.max(np.linalg.norm(F[1:-1], axis=1)))
        if fmax < fmax_tol and it >= climb_after:
            break
        # FIRE integration (endpoints fixed below)
        P = float(np.sum(F * vel))
        if P > 0:
            Np += 1
            vel = (1 - a_fire) * vel + a_fire * np.linalg.norm(vel) * (F / (np.linalg.norm(F) + 1e-12))
            if Np > 5:
                dt = min(dt * f_inc, dtmax)
                a_fire *= f_a
        else:
            vel[:] = 0.0
            Np = 0
            dt *= f_dec
            a_fire = a_start
        vel = vel + dt * F
        R = R + dt * vel
        R[0], R[-1] = r_start, r_end
    E = np.array([pes.energy(p) for p in R])
    ci = int(E[1:-1].argmax()) + 1
    return NEBResult(band=R, ts_index=ci, ts_position=R[ci], ts_energy=float(E[ci]),
                     fmax=fmax, converged=bool(fmax < fmax_tol), iterations=it + 1)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_neb.py -v`
Expected: PASS (3 passed). ~1–2 s (Müller-Brown converges in ~900 iterations, DoubleWell ~201).

- [ ] **Step 5: Run the whole saddle suite + confirm no regression**

Run: `uv run pytest tests/atomistic_foundation/test_saddle_pes.py tests/atomistic_foundation/test_saddle_neb.py -v`
Expected: 6 passed.

- [ ] **Step 6: Commit**

```bash
git add atomistic_foundation/saddle/neb.py tests/atomistic_foundation/test_saddle_neb.py
git commit -m "feat(saddle): climbing-image NEB; finds Muller-Brown saddle to 3e-4 (analytic-validated)"
```

---

## Self-Review

- **Spec coverage:** `PES` protocol + `MullerBrown` + `DoubleWell` (Task 1) ✓; `cineb` + `NEBResult` with honest `converged` (Task 2) ✓; analytic-gradient-vs-FD checks (Task 1) ✓; MB-saddle, DoubleWell-saddle, honest-non-convergence tests (Task 2) ✓; published-value assertions ✓; no `slow` marker (all pure numpy) ✓.
- **Placeholder scan:** none — all code copied from the verified grounding/verification scripts (MB dist 3e-4, DoubleWell dist 0.0, starved converged=False all measured).
- **Type consistency:** `cineb` consumes the `PES` protocol from `pes.py`; `MullerBrown`/`DoubleWell` implement `energy`/`gradient` with the exact signatures the protocol declares; `NEBResult.converged` is `bool(fmax < fmax_tol)`, matching the honest-reporting constraint.
