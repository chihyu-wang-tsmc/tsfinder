# Design — Bofill quasi-Newton Hessian update for the saddle refiner

Python 3.12, `uv`, same repo. Extends `atomistic_foundation/saddle/refine.py` (M18).
**Replaces the per-step finite-difference Hessian with ONE exact Hessian plus gradient-difference
updates, so refiner cost stops scaling as `n_steps × 2·3n` gradients and becomes `2·3n + n_steps`.**

> **Why (grounded, not speculative):** the refiner's per-step cost is one FD Hessian = `2·3n`
> gradient evaluations. At SiHCl₃'s 5 atoms that was 30 gradients/step — 4 steps, 19 min, fine. Every
> vendor reaction is **26–33 atoms**: 156–198 gradients/step. A 26-atom b3lyp-d3/def2-TZVP gradient
> runs ~10 s on GPU (scaled from the measured 3.7 s at 11 atoms), so one refiner step is ~26 min and
> a 4–5 step refinement is ~2 h — per reaction, times eight reactions. The Hessian is the entire
> cost; the update makes steps 2–N nearly free.

## Why Bofill specifically (not BFGS)

BFGS/DFP enforce **positive-definiteness** — exactly wrong here, because mode-following *depends on*
the negative eigenvalue surviving in the updated Hessian. Bofill is the standard saddle-search update:
a scalar-weighted mix of symmetric-rank-1 (Murtagh–Sargent) and Powell-symmetric-Broyden, both of
which preserve symmetry without imposing definiteness. SR1 is accurate but unstable when its
denominator vanishes; PSB is stable but slower; Bofill's weight `φ` interpolates by how nearly
singular SR1 is, giving SR1 behaviour when it is trustworthy and PSB when it is not.

With `dx = x_{k+1} − x_k`, `dg = g_{k+1} − g_k`, `e = dg − H dx`:

```
φ    = (eᵀdx)² / ((eᵀe)(dxᵀdx))                       # in [0,1]; 1 ⇒ pure SR1
H_SR1 = H + (e eᵀ) / (eᵀdx)
H_PSB = H + (e dxᵀ + dx eᵀ)/(dxᵀdx) − (dxᵀe)(dx dxᵀ)/(dxᵀdx)²
H    ← φ·H_SR1 + (1−φ)·H_PSB
```

## Components

### `atomistic_foundation/saddle/refine.py` — new private helper + new keyword

- `_bofill_update(H, dx, dg) -> np.ndarray`: the formula above; **returns `H` unchanged** when
  `dxᵀdx` or `eᵀe` underflows (`< 1e-12`) — a degenerate step must not produce `nan`s that silently
  poison every later step. Symmetrized on return (`0.5*(H + Hᵀ)`) against round-off drift.
- `refine_saddle(..., hessian_recompute: int | None = None)`:
  - `None` (**default**) = current behaviour exactly: exact FD Hessian every step. The M18 grounded
    result and its slow regression stay bit-for-bit reproducible; nobody's existing call changes.
  - `k ≥ 1` = exact FD Hessian on step 0 and every `k`-th step thereafter; Bofill update otherwise.
- **Trust-then-verify guards.** After each *updated* (non-exact) step, if either
  (a) the followed mode has **rotated** away from the one being climbed (|⟨v_prev, v_now⟩| below
  `mode_overlap_tol`), or (b) `fmax` rose,
  then **discard the update, recompute the exact Hessian, and retry that step**.

  > **Not a negative-mode COUNT check.** The first version of this guard compared negative-mode
  > counts, which fires on the forced-uphill branch's legitimate 0→1 transition as the walk enters
  > the barrier — discarding *correct* updates at exactly the transition the refiner exists to
  > handle, at a cost of `2·3n` gradients each time. The count cannot distinguish discovery from
  > corruption; mode overlap can. Regression-tested.

  **Limits of these guards (measured, not assumed).** They catch a Hessian whose *eigenvectors* or
  *inertia* go wrong. They do NOT catch one with correct eigenvectors and inertia but wrong
  **scale** — the realistic Bofill drift mode — because the resulting steps are merely too small:
  fmax never rises and the mode never rotates. A deliberately `50×`-scaled Hessian with `k=99` was
  measured to stall for 30 steps on one exact Hessian, returning an honest `converged=False`. So the
  guarantee is **"cannot lose the negative mode, and never falsely claims convergence"** — NOT
  "cannot do worse than the exact path". Small `k` (~5) bounds the drift; large `k` risks the stall.
- `RefineResult` gains `exact_hessians: int` — how many FD Hessians were actually built. Without it
  "did the update help?" is unanswerable from the result, and a silently-degrading guard would look
  identical to a working update.

## Tests — `tests/atomistic_foundation/test_saddle_refine.py` (extend)

**Fast (default CI, no DFT):**
1. **Update reproduces the exact path's answer:** double-barrier diatomic, `hessian_recompute=5`
   from r=1.4 → same saddle r=2 within 1e-3, `converged=True`. The correctness claim.
2. **It actually saves Hessians:** same run reports `exact_hessians < steps` (and `== 1` when
   `steps ≤ 5`). Pins the *point* of the feature — test 1 alone would pass if the flag were ignored.
3. **Default is unchanged:** `hessian_recompute=None` → `exact_hessians == steps`; the anti-well and
   trust-radius tests keep their current expected values. Regression by construction.
4. **Bofill algebra:** on a random symmetric `H` and a *quadratic* map, one update reproduces the
   true Hessian to ~1e-8 along `dx` (secant condition `H_new dx == dg`). Tests the formula, not the
   loop.
5. **Degenerate step is a no-op:** `_bofill_update(H, 0, 0)` returns `H` unchanged, no `nan`.
6. **Guard engages:** with a deliberately corrupted update (monkeypatched `_bofill_update` returning
   a positive-definite matrix, destroying the negative mode), the run still converges to the saddle
   and reports `exact_hessians > 1`. Pins the recovery path, which is otherwise never exercised.
   Uses the double-barrier, NOT the anti-well — the anti-well is exactly quadratic, so the first
   exact-Hessian Newton step lands on the saddle and no update is ever taken.
7. **Legitimate curvature discovery is NOT punished:** double barrier from r=1.4 with
   `hessian_recompute=5` costs `exact_hessians == 1`. The regression for the count-guard error.
8. **The fmax back-out fires on its own:** an over-scaled-and-flipped update with
   `mode_overlap_tol=0` (overlap guard disabled) still triggers recomputes. Test 6 alone cannot
   attribute the recovery to a specific guard.
9. **`hessian_recompute` validation:** `0` and negative raise `ValueError` (`0` would otherwise be a
   `ZeroDivisionError` on the second iteration).

**Slow (`@pytest.mark.slow`):** SiHCl₃ regression re-run with `hessian_recompute=5` — must reach
`classify_stationary_point` `n_negative == 1` and `fmax ≤ 0.02`, with `exact_hessians < steps`.
The claim is "same verified TS, fewer Hessians", so both halves are asserted.

## Honest-reporting rules (binding)

- `converged` stays `fmax < fmax_tol` from the real gradient at the returned geometry.
- The guard's recomputes are **reported, not hidden**: if updates keep failing, `exact_hessians`
  rises to `steps` and the speedup honestly disappears rather than the refiner quietly accepting
  bad steps.
- Any speedup quoted in results docs must come from a *measured* run (`exact_hessians` and wall
  clock), never from the `2·3n + k` arithmetic above.

## Acceptance

Fast tests above pass in default CI; existing refiner/classifier/minimizer suites green; the slow
SiHCl₃ regression reaches the same verified TS with strictly fewer exact Hessians than steps.
Then — the reason this exists — reaction 4's 26-atom refinement runs in one Hessian's cost plus
change instead of one per step.

## Out of scope (deferred)

P-RFO / rational-function steps; GPU-side analytic Hessians; using the updated Hessian to seed the
classifier (certification stays an independent exact-Hessian check — a TS certified with an
*approximate* Hessian would undercut the one rule this project does not bend).
