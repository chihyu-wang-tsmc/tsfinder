# Stationary-Point Classifier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `classify_stationary_point(pes, x)` — finite-difference Hessian on any `PES`, trans/rot projected out, negative vibrational modes counted (0 = minimum, 1 = TS, ≥2 = higher-order saddle).

**Architecture:** New module `atomistic_foundation/saddle/verify.py` with `StationaryPoint` (frozen dataclass) and `classify_stationary_point`. Pure `PES`-protocol consumer like `cineb`/`fire_minimize`. Diagonalizes the Hessian restricted to an orthonormal basis of the trans/rot complement (NEVER P@H@P + magnitude slice — that bug silently drops a saddle's negative mode).

**Tech Stack:** Python 3.12, numpy, `uv`, pytest with `@pytest.mark.slow` for DFT.

## Global Constraints

- `uv` only — never bare `pip`.
- `is_stationary = bool(fmax < fmax_tol)` from the real gradient — NEVER hardcoded.
- Vibrational modes = eigenvalues of `Q.T @ H @ Q` where Q spans the trans/rot complement; no magnitude-based slicing anywhere.
- Fast tests (no DFT) in default CI; DFT tests carry `@pytest.mark.slow`.
- Commit trailer ends with:
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_01Duay6GrJXiFaUoaShv5tEc`

---

### Task 1: `classify_stationary_point` + `StationaryPoint` + fast analytic tests

**Files:**
- Create: `atomistic_foundation/saddle/verify.py`
- Test: `tests/atomistic_foundation/test_saddle_verify.py`

**Interfaces:**
- Consumes: `PES` protocol (`energy(x)`, `gradient(x)`); `_fmax` from `atomistic_foundation/saddle/minimize.py`.
- Produces:
  - `StationaryPoint(fmax: float, vib_eigenvalues: np.ndarray, n_negative: int, n_trans_rot: int, is_stationary: bool)` — frozen dataclass.
  - `classify_stationary_point(pes, x, *, fmax_tol=0.05, h=0.01, neg_tol=1e-3) -> StationaryPoint`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/atomistic_foundation/test_saddle_verify.py
import numpy as np
import pytest
from atomistic_foundation.saddle.verify import classify_stationary_point, StationaryPoint


class _Diatomic:
    """Two 'atoms', V = sign*(r-1)^2 with r=|p1-p0|: sign=+1 a minimum at r=1, sign=-1 a saddle.
    Linear geometry -> exercises the rank-5 trans/rot path; exactly ONE vibrational mode."""

    def __init__(self, sign):
        self.sign = float(sign)

    def energy(self, x):
        p = np.asarray(x, float).reshape(2, 3)
        r = np.linalg.norm(p[1] - p[0])
        return self.sign * (r - 1.0) ** 2

    def gradient(self, x):
        p = np.asarray(x, float).reshape(2, 3)
        d = p[1] - p[0]
        r = np.linalg.norm(d)
        g1 = self.sign * 2.0 * (r - 1.0) * d / r
        return np.concatenate([-g1, g1])


_X_EQ = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])          # r = 1 exactly


def test_minimum_classified():
    sp = classify_stationary_point(_Diatomic(+1), _X_EQ)
    assert isinstance(sp, StationaryPoint)
    assert sp.is_stationary is True
    assert sp.n_trans_rot == 5                     # linear
    assert len(sp.vib_eigenvalues) == 1
    assert sp.n_negative == 0


def test_saddle_classified_bug_b_regression():
    # THE regression: under the magnitude-slice bug the single negative eigenvalue sorts below the
    # projected-out ~0 modes and is silently dropped -> n_negative would be 0. Must be 1.
    sp = classify_stationary_point(_Diatomic(-1), _X_EQ)
    assert sp.is_stationary is True
    assert sp.n_negative == 1
    assert sp.vib_eigenvalues[0] < -0.1            # a clearly negative curvature, not noise


def test_nonstationary_reported_honestly():
    x = np.array([0.0, 0.0, 0.0, 1.3, 0.0, 0.0])   # r=1.3: not stationary on the well
    sp = classify_stationary_point(_Diatomic(+1), x)
    assert sp.is_stationary is False               # fmax honest
    assert sp.n_negative == 0                      # mode count still computed, independently


def test_rejects_bad_shape():
    with pytest.raises(ValueError):
        classify_stationary_point(_Diatomic(+1), np.zeros((2, 3)))   # not 1-D
    with pytest.raises(ValueError):
        classify_stationary_point(_Diatomic(+1), np.zeros(7))        # not a multiple of 3
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --extra dev --extra gpu pytest tests/atomistic_foundation/test_saddle_verify.py -v`
Expected: FAIL with `ModuleNotFoundError: atomistic_foundation.saddle.verify`

- [ ] **Step 3: Write the implementation**

```python
# atomistic_foundation/saddle/verify.py
"""Stationary-point classifier: is a geometry a minimum, a transition state, or a higher-order saddle
of the PES it is given? Finite-difference Cartesian Hessian, translations/rotations projected out,
negative vibrational modes counted: 0 = minimum, 1 = true first-order saddle (TS), >=2 = higher-order.

"Exactly one negative Hessian eigenvalue" IS the definition of a TS — a small force plus "above both
endpoints" is suggestive, not proof. The classifier verdicts the PES it is GIVEN: verifying an
ML-found TS against reality means running this on the DFT PES, not the ML one.

Sign counts need no mass-weighting (Sylvester's law of inertia: congruence preserves the signature);
eigenvalues are curvatures in Ha/Angstrom^2, NOT frequencies — cm^-1 needs masses and is out of scope.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .pes import PES
from .minimize import _fmax


@dataclass(frozen=True)
class StationaryPoint:
    fmax: float                    # max per-atom force norm at x
    vib_eigenvalues: np.ndarray    # Hessian eigenvalues on the trans/rot complement (ascending)
    n_negative: int                # 0 = minimum, 1 = TS, >=2 = higher-order saddle
    n_trans_rot: int               # 5 (linear geometry) or 6 (bent)
    is_stationary: bool            # fmax < fmax_tol — NEVER hardcoded; mode count is only
                                   # chemically meaningful when this is True


def _trans_rot_basis(x: np.ndarray) -> np.ndarray:
    """Orthonormal basis (n_coords, 5 or 6) of the translation+rotation subspace at geometry x.
    Rank is 6 for a bent molecule, 5 for a linear one (rotation about the axis vanishes); an SVD
    with a singular-value cutoff handles both. Generators about the centroid — the SPAN is what
    matters for the signature, so no mass-weighting."""
    p = x.reshape(-1, 3)
    centroid = p.mean(axis=0)
    cols = []
    for d in range(3):                              # translations
        v = np.zeros_like(p)
        v[:, d] = 1.0
        cols.append(v.reshape(-1))
    for d in range(3):                              # rotations: e_d x (r - centroid)
        e = np.zeros(3)
        e[d] = 1.0
        cols.append(np.cross(e, p - centroid).reshape(-1))
    M = np.stack(cols, axis=1)
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, s > 1e-8]


def classify_stationary_point(pes: PES, x, *, fmax_tol: float = 0.05, h: float = 0.01,
                              neg_tol: float = 1e-3) -> StationaryPoint:
    """Classify geometry `x` on `pes`. Cost: 2*3n+1 gradient evaluations (central differences)."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.shape[0] % 3 != 0:
        raise ValueError(f"x must be a 1-D vector of length 3n; got shape {x.shape}")
    n = x.shape[0]
    fmax = _fmax(-np.asarray(pes.gradient(x)))

    H = np.zeros((n, n))
    for i in range(n):
        xp = x.copy(); xp[i] += h
        xm = x.copy(); xm[i] -= h
        H[i] = (np.asarray(pes.gradient(xp)) - np.asarray(pes.gradient(xm))) / (2 * h)
    H = 0.5 * (H + H.T)

    B = _trans_rot_basis(x)                          # (n, 5 or 6)
    # Diagonalize H restricted to the ORTHOGONAL COMPLEMENT of trans/rot. Never diagonalize P@H@P
    # and slice by magnitude: eigvalsh sorts ascending, so a saddle's negative mode sorts BELOW the
    # projected-out ~0 modes and a "largest n_vib" slice silently drops exactly the mode this module
    # exists to detect (invisible on minima, wrong only at saddles).
    U = np.linalg.svd(B, full_matrices=True)[0]
    Q = U[:, B.shape[1]:]                            # orthonormal basis of the complement
    vib = np.linalg.eigvalsh(Q.T @ H @ Q)

    return StationaryPoint(fmax=fmax, vib_eigenvalues=vib,
                           n_negative=int((vib < -neg_tol).sum()),
                           n_trans_rot=int(B.shape[1]),
                           is_stationary=bool(fmax < fmax_tol))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --extra dev --extra gpu pytest tests/atomistic_foundation/test_saddle_verify.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/saddle/verify.py tests/atomistic_foundation/test_saddle_verify.py
git commit -m "feat: stationary-point classifier (Hessian modes on any PES)"
```

---

### Task 2: Slow DFT regression — the grounded ML-TS verification, controls included

**Files:**
- Modify: `tests/atomistic_foundation/test_saddle_verify.py` (append)

**Interfaces:**
- Consumes: `classify_stationary_point` (Task 1); `CachedDFTPES`; `MethodConfig`; `get_backend`.

- [ ] **Step 1: Append the slow regression test**

```python
# appended to tests/atomistic_foundation/test_saddle_verify.py

def _dft_pes():
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    return CachedDFTPES(("H", "C", "N"), cfg, get_backend("cpu"), max_cache=1024)


# Geometries from the grounded first-verified-ML-TS run (docs/results/2026-07-11-first-verified-ml-ts.md).
# Relaxed with fire_minimize to fmax<0.03; the ML TS validated at DFT fmax 0.0331.
_HCN_MIN = np.array([-1.10473090e+00,  1.88850830e-18,  1.99479015e-16, -8.04609040e-03,  1.56061121e-16,
                     3.49946682e-16,  1.19278169e+00, -4.98711737e-17, -3.26773176e-16])
_HNC_MIN = np.array([ 1.93946759e+00,  6.37596081e-01, -6.34085505e-15, -1.78718501e-01, -2.03640051e-01,
                     1.53248049e-14,  9.89259476e-01,  1.66066252e-01, -1.22813960e-14])
_ML_TS = np.array([ 0.38752300, -1.16791124,  0.00000000, -0.06479302,  0.05989829,  0.00000000,
                    1.21211538, -0.09066981,  0.00000000])
```

Then the test body:

```python
@pytest.mark.slow
def test_dft_classifies_ml_ts_and_minima_controls():
    # The exact analysis that verified the first ML-found TS, with the controls that caught both
    # historical bugs. If the controls fail, the classifier is untrustworthy regardless of the TS row.
    pes = _dft_pes()
    hcn = classify_stationary_point(pes, _HCN_MIN)
    hnc = classify_stationary_point(pes, _HNC_MIN)
    ts = classify_stationary_point(pes, _ML_TS)
    # controls first: both relaxed minima must be clean
    assert hcn.is_stationary and hcn.n_negative == 0 and hcn.n_trans_rot == 5   # linear
    assert hnc.is_stationary and hnc.n_negative == 0 and hnc.n_trans_rot == 6   # bent
    # the claim under test: exactly one negative mode at the ML TS
    assert ts.is_stationary and ts.n_negative == 1 and ts.n_trans_rot == 6
    assert ts.vib_eigenvalues[0] < -0.1            # grounded: -0.4879, far above the noise floor
```

- [ ] **Step 2: Verify fast suite still passes and slow is deselected by default**

Run: `uv run --extra dev --extra gpu pytest tests/atomistic_foundation/test_saddle_verify.py -v`
Expected: 4 passed, 1 deselected.

- [ ] **Step 3: Run the slow test explicitly**

Run: `uv run --extra dev --extra gpu pytest tests/atomistic_foundation/test_saddle_verify.py -v -m slow`
Expected: 1 passed (~4–5 min: 3 geometries x 19 SCFs).

- [ ] **Step 4: Commit**

```bash
git add tests/atomistic_foundation/test_saddle_verify.py
git commit -m "test: slow DFT regression for classifier (ML TS + minima controls)"
```
