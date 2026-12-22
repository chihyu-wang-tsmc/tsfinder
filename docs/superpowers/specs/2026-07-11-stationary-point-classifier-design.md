# Design — stationary-point classifier (Hessian mode verification on any PES)

Python 3.12, `uv`, same repo. Follows the first-verified-ML-TS result (master `02b1494`). **This turns
the Hessian mode analysis that rigorously verified the first ML-found TS into a proper module:
`classify_stationary_point(pes, x)` computes a finite-difference Cartesian Hessian on any `PES`,
projects out translations/rotations, and counts negative vibrational modes — 0 = minimum, 1 = true
first-order saddle (TS), ≥2 = higher-order saddle. Every future TS claim needs exactly this check.**

> **Why (grounded, not speculative):** "exactly one negative Hessian eigenvalue" IS the definition of
> a transition state — small force + "above both endpoints" is suggestive, not proof. The verification
> of the first ML TS hit two real bugs, both caught by minima controls (not code reading):
> (a) the raw Cartesian Hessian showed 2 negative modes at the relaxed HCN minimum — LINEAR-molecule
> rotational modes contaminated to −0.011 by the residual gradient (fmax 0.024); fixed by projecting
> trans/rot out. (b) After projecting P@H@P, slicing the "largest n_vib" eigenvalues silently DROPPED
> the saddle's negative mode (eigvalsh sorts ascending, so −0.488 sorts below the projected-out ~0
> modes) — a bug invisible on minima and wrong only at saddles, in the false-negative direction. Fixed
> by diagonalizing H restricted to an orthonormal basis of the trans/rot complement. Verified results:
> ML TS vib eigenvalues [−0.4879, 1.2575, 5.2837] → exactly 1 negative; HCN (linear, 5 trans/rot)
> [0.2965, 0.2965, 1.9758, 9.9994] and HNC (bent, 6) [0.2018, 1.9877, 8.7661] → 0 negative. That
> analysis lives only in scratchpad scripts; unrecorded, both bugs WILL be re-introduced.

---

## 0. Grounding (measured on this stack)

- Central-difference Hessian on `CachedDFTPES` (h=0.01 Å, 2·3n gradient evals; 18 for 3 atoms ≈ 60 s)
  reproduces the saddle/minima signatures above with both controls passing.
- The trans/rot subspace is rank 6 for a bent geometry and rank 5 for a linear one; an SVD of the six
  generator vectors (3 translations + 3 rotations about the centroid) with a 1e-8 singular-value
  cutoff handles both automatically (measured: HCN → 5, HNC/TS → 6).
- Sign counts need no mass-weighting: Sylvester's law of inertia — congruence transforms preserve the
  signature. Mass-weighting changes eigenVALUES (frequencies), not the count of negative ones.

---

## 1. Components

### `atomistic_foundation/saddle/verify.py` — `classify_stationary_point` + `StationaryPoint`
- `StationaryPoint` (frozen dataclass):
  - `fmax: float` — max per-atom force norm at `x` (same convention as `minimize._fmax`).
  - `vib_eigenvalues: np.ndarray` — eigenvalues of the Hessian restricted to the trans/rot complement
    (ascending; length 3n − n_trans_rot).
  - `n_negative: int` — count of `vib_eigenvalues < -neg_tol`. 0 = minimum, 1 = TS, ≥2 = higher-order.
  - `n_trans_rot: int` — 5 (linear) or 6 (bent); reported so callers can sanity-check geometry class.
  - `is_stationary: bool` — `fmax < fmax_tol`, honestly computed, NEVER hardcoded. The mode count is
    only chemically meaningful at a stationary point; the classifier still reports both so a caller
    can see "1 negative mode but fmax 0.4" and know the geometry is not yet converged.
- `classify_stationary_point(pes, x, *, fmax_tol=0.05, h=0.01, neg_tol=1e-3) -> StationaryPoint`:
  1. Validate `x`: 1-D, length a multiple of 3 (raise `ValueError` otherwise; same contract as
     `fire_minimize`).
  2. `fmax` from one `pes.gradient(x)` call.
  3. Central-difference Cartesian Hessian: for each of 3n coords, `(g(x+h·e_i) − g(x−h·e_i)) / 2h`;
     symmetrize `(H + H.T)/2`. Cost: 2·3n gradient calls (plus the fmax one).
  4. Trans/rot basis at `x`: 3 translation vectors + 3 rotation generators `e_d × (r_atom − centroid)`;
     orthonormalize by SVD, keep singular values > 1e-8 (rank 5 linear / 6 bent).
  5. **Diagonalize the complement restriction** `Q.T @ H @ Q` where `Q` spans the orthogonal
     complement of the trans/rot subspace (from the full SVD). NEVER diagonalize `P@H@P` and slice by
     magnitude — that is exactly bug (b); state this in a comment.
  6. `n_negative = (vib < -neg_tol).sum()`.
- Works on any `PES` (analytic / DFT / ML) — pure protocol consumer, like `cineb`/`fire_minimize`.

### Tests — `tests/atomistic_foundation/test_saddle_verify.py`
- **Fast (default CI, no DFT):** a test-local diatomic analytic PES with 6 Cartesian coords (2 "atoms"),
  `V = ±(r − 1)²` where `r = |p1 − p0|`, analytic gradient. A diatomic is LINEAR → exercises the
  rank-5 trans/rot path, and has exactly ONE vibrational mode:
  1. **Minimum classified:** `V=(r−1)²` at `x` with r=1 on axis → `is_stationary`, `n_trans_rot == 5`,
     `len(vib_eigenvalues) == 1`, `n_negative == 0`.
  2. **Saddle classified (the bug-(b) regression):** `V=−(r−1)²` at r=1 → `n_negative == 1`. Under the
     magnitude-slice bug this mode is silently dropped (the single negative eigenvalue sorts below the
     projected ~0s) — this test pins the fix.
  3. **Non-stationary reported honestly:** same well at r=1.3 → `is_stationary is False` while the
     Hessian still classifies (n_negative computed); pins that the two facts are independent.
  4. **Input validation:** non-1-D or non-multiple-of-3 `x` raises `ValueError`.
- **Slow (`@pytest.mark.slow`):** the grounded DFT regression, controls included — the exact analysis
  that verified the first ML TS: ML TS geometry (from the result doc: C at origin-frame coords stored
  in the test) → `n_negative == 1`; relaxed HCN → 0 with `n_trans_rot == 5`; relaxed HNC → 0 with 6.
  Geometries are hard-coded from the grounded run (the npz is scratchpad-transient).

---

## 2. Honest-reporting rules (binding)

- `is_stationary` is `fmax < fmax_tol` from the real gradient — never hardcoded. A non-stationary
  input still gets a mode count, but the dataclass exposes both so no caller can mistake "1 negative
  mode at fmax 0.4" for a verified TS.
- The classifier verdicts the PES it is GIVEN. Classifying on the ML surface says nothing about the
  DFT surface — verifying an ML-found TS means running this on the **DFT** PES, as the result doc did.
- Bug (b) (magnitude-slice dropping the saddle mode) must be pinned by a fast test forever; it lies
  only at saddles — the exact claim this module exists to check.
- No mass-weighting: eigenvalues are reported in Ha/Å² (curvatures, not frequencies); converting to
  cm⁻¹ needs masses and is out of scope. The NUMBER of negative modes is mass-independent (Sylvester).

---

## 3. Milestone & acceptance

**Accept:** `classify_stationary_point` returns a `StationaryPoint` whose `n_negative` is 0 at the
analytic diatomic minimum, 1 at the analytic diatomic saddle (regression for bug (b)), with
`n_trans_rot == 5` on the linear diatomic; honest `is_stationary` on a non-stationary input; input
validation. Slow DFT regression reproduces the grounded ML-TS verification (TS → 1, HCN → 0 with 5,
HNC → 0 with 6). Fast tests in default CI; existing suite stays green.

**Out of scope (deferred):** mass-weighted frequencies (cm⁻¹) / thermochemistry; analytic Hessians;
IRC following from the TS; Hessian-based TS refinement (eigenvector-following); using the classifier
inside cineb.

---

## 4. Risks & caveats

- **Finite-difference cost on DFT:** 2·3n+1 gradient evals (19 SCFs ≈ 90 s for 3 atoms; scales
  linearly in n). Fine for verification; not for use inside optimization loops (deferred).
- **`h` and `neg_tol` interplay:** contamination from residual gradient at loosely-converged points
  (~0.011 at fmax 0.024, grounded) is handled by the projection, not by `neg_tol`; `neg_tol=1e-3`
  guards numerical noise only. A truly soft mode near zero could still flip sign — callers needing
  certainty tighten the stationary point first (that is what the minimizer is for).
- **Rotation generators at the centroid** (not mass-weighted center): fine for the signature —
  the span of the trans/rot subspace is the same; only frequencies would care.
