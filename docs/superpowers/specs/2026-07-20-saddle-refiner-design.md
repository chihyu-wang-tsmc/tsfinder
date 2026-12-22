# Design — saddle refiner (Hessian mode-following on any PES)

Python 3.12, `uv`, same repo. Follows the SiHCl₃ second-verified-TS result (master `13d16bf`+).
**Promotes the grounded eigenvector-following prototype to `atomistic_foundation/saddle/refine.py`:
`refine_saddle(pes, x0)` walks from a near-ridge guess to a first-order saddle on the REAL surface —
projected-Hessian Newton steps, uphill along the negative mode, downhill along the rest. The last
mile that CI-NEB on a learned surface kept missing.**

> **Why (grounded, not speculative):** SiHCl₃'s TS eluded ML+cineb (3000 iters, fmax stuck 0.059,
> climbing image drifting down the product tail — the learned ridge is smoothed and band-AL
> reinforces the late region). The prototype refiner, started from the linear-path top, converged in
> **4 steps / 19 min / 155 SCFs** to a verified TS (fmax 0.0142, exactly one negative mode −0.225,
> three-center geometry H–Cl 1.607). Every step held n_neg=1; energy slid 4.07→2.50 eV. Cost per
> step ≈ one projected Hessian = 2·3n gradient evals.

## Components

### `atomistic_foundation/saddle/refine.py` — `refine_saddle` + `RefineResult`
- `RefineResult` (frozen dataclass): `x` (d,) final geometry, `energy` (float at `x`), `fmax`
  (float, max per-atom force norm at `x`), `converged` (bool = `fmax < fmax_tol`, NEVER hardcoded),
  `steps` (int, Hessian steps taken). Deliberately does NOT classify — certification stays the
  classifier's job (`classify_stationary_point` on the result), one verdict tool, no duplication.
- `refine_saddle(pes, x0, *, fmax_tol=0.02, max_steps=20, trust=0.25, h=0.01, eig_floor=0.02)
  -> RefineResult`:
  1. Validate `x0` (1-D, length multiple of 3 — same contract as the saddle family).
  2. Loop ≤ `max_steps`: gradient → `fmax`; if `< fmax_tol` stop (top-of-loop, like the minimizer).
  3. Projected Hessian: reuse `verify`'s finite-difference Hessian and trans/rot complement basis —
     the Hessian loop is EXTRACTED from `classify_stationary_point` into a shared private helper
     `_fd_hessian(pes, x, h)` in `verify.py` (used by both; no behavior change to the classifier).
  4. Eigendecompose `Qᵀ H Q` → (λ, V); mode-space gradient `gv = Vᵀ Qᵀ g`.
  5. Newton step per mode `dq_i = −gv_i / λ_i` with `|λ|` floored at `eig_floor` (flat-mode guard);
     if `λ_min > −1e-3` (no negative mode yet) flip the lowest mode's step to walk UPHILL along it.
  6. Map back (`Q V dq`), cap step norm at `trust`, take the step.
  7. Return with the FINAL geometry's gradient-based `fmax` (recomputed if a step was taken after
     the last check — the reported fmax must describe the returned `x`).
- Pure `PES`-protocol consumer (analytic / DFT / ML), like the whole saddle family.

### Tests — `tests/atomistic_foundation/test_saddle_refine.py`
- **Fast (default CI, no DFT):** reuse the diatomic pattern (6 coords, linear, rank-5):
  1. **Converges to a known saddle:** anti-well `V=−(r−1)²` from r=1.3 → r→1.0 within 1e-3,
     `converged=True`, `fmax < fmax_tol`. (Negative mode present from the start — natural Newton.)
  2. **No-negative-mode start:** double-barrier diatomic `V=(r−1)²(r−3)²` (minima r=1,3; saddle
     r=2) started at r=1.4 (positive curvature) → the forced-uphill branch engages and it converges
     to r=2. Pins the branch the SiH₄-style plateau needs.
  3. **Trust radius:** with `max_steps=1` from a far start, `‖x₁−x₀‖ ≤ trust` (+1e-9).
  4. **Honest non-convergence:** `max_steps=1` from far → `converged=False`, fmax describes the
     returned geometry.
  5. **Input validation:** non-1-D / non-multiple-of-3 raises `ValueError`.
  6. **Classifier unchanged:** existing `test_saddle_verify.py` suite stays green after the
     `_fd_hessian` extraction (regression by construction).
- **Slow (`@pytest.mark.slow`):** the grounded SiHCl₃ regression — from the hard-coded linear-top
  geometry (t=0.583), `refine_saddle` on `CachedDFTPES` (pbe/def2-svp) converges in ≤ 8 steps and
  `classify_stationary_point` at the result gives `n_negative == 1` (grounded: 4 steps, −0.225).

## Honest-reporting rules (binding)
- `converged` = `fmax < fmax_tol` from the real gradient at the RETURNED geometry.
- The refiner converges to A first-order saddle near its start — not "the right TS" globally; a bad
  start refines to a different (or no) saddle. Certification + relevance stay with the classifier
  and the surrounding workflow. Docstring states this.
- Failure modes (no negative mode at a flat start, oscillation, max_steps) return honestly
  `converged=False`; never silently loosened.

## Acceptance
Fast analytic tests (known saddle, forced-uphill branch, trust cap, honest non-convergence,
validation) pass in default CI; classifier suite untouched-green after the `_fd_hessian` extraction;
slow SiHCl₃ regression converges ≤ 8 steps with classifier n_neg=1. Existing suite green.

## Out of scope (deferred)
P-RFO / rational-function steps; quasi-Newton Hessian updates (Bofill) to cut per-step cost;
automatic start-point selection (from a scan or a band); line searches; using the refiner inside
cineb.
