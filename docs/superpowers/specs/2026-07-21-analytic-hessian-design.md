# Design — analytic Hessian for certification (M22)

Python 3.12, `uv`, same repo. Wires gpu4pyscf's analytic Hessian into the stationary-point
classifier, replacing the finite-difference Hessian at the certification step.

> **Why (grounded, and a corrected assumption):** the certification Hessian is `2·3n` gradient
> solves — ~33 min on a 26-atom system, the single dominant cost of the reaction-4 pipeline, run
> up to four times per reaction while resolving soft modes. I had deferred analytic Hessians partly
> on the belief that gpu4pyscf might not support them for our exact method. **An API probe on
> 2026-07-21 refuted that:** gpu4pyscf 1.7.4 exposes `gpu4pyscf.df.hessian.RKS` (density-fitted RKS,
> our exact config) and `gpu4pyscf.hessian.dispersion` (the D3 contribution). So the deferral was
> pure prioritization; the probe removed the one real uncertainty and moved this up.

## What it buys, beyond speed

The finite-difference Hessian carries an `O(gradient_noise / h)` error, so a near-zero eigenvalue is
only resolved to ~`5e-4` and its *sign* can flip with the step size `h`. Reaction 4 cost ~4 h of
GPU running the Hessian at four step sizes twice, just to decide whether a `-0.0013` soft mode was
real. **An analytic Hessian has no `h`** — eigenvalues are exact to SCF convergence, so that entire
class of ambiguity (and the h-sweep it forces) disappears. This is the larger win; the ~30×
speed-up is secondary.

## The envelope-theorem framing (why gradient was already cheap but Hessian is not)

`E(x) = min_C ℰ(C, x)` is a bilevel value function (outer: nuclei `x`; inner: electrons `C`, the
SCF). The gradient is the envelope-theorem term `∂ℰ/∂x|_{C*}` — no `dC*/dx` needed, hence analytic
and cheap (gradient.py). The Hessian needs `dC*/dx`, the coupled-perturbed-SCF response (implicit
function theorem on the inner optimum) — the backend solves it internally in `mf.Hessian()`. This is
one analytic solve, not `2·3n` gradient solves.

## Components

### `ts_finder/method/hessian.py` — `hessian_matrix(species, cfg, backend)`
- Reuses `_converged_mf` (same robustness ladder as the gradient path) → `mf.Hessian().kernel()`.
- Backend returns `(natm, natm, 3, 3)` Ha/Bohr²; reshape `[i,j,a,b] → [3i+a, 3j+b]` via
  `transpose(0,2,1,3).reshape(3n,3n)`, unit-convert `÷ _ANGSTROM_PER_BOHR²`, symmetrize — a drop-in
  for `_fd_hessian`'s output (same shape, ordering, units, symmetry).
- CuPy → NumPy via the existing `_to_numpy`.

### `atomistic_foundation/saddle/dft_pes.py` — `DFTPES.hessian(x)`
- Thin adapter: `hessian_matrix(self._species(x), cfg, backend)`. `CachedDFTPES` inherits it (the
  Hessian is one solve at one geometry — not cached, and not worth caching).

### `atomistic_foundation/saddle/verify.py` — classifier dispatch
- `classify_stationary_point(..., use_analytic=True)`: use `pes.hessian(x)` when the PES provides it
  and `use_analytic` is True; else the finite-difference path. `StationaryPoint` gains
  `hessian_source ∈ {"analytic","finite-difference"}` so which path ran is always visible in the
  result (a silently-wrong Hessian source must never be indistinguishable from the validated one).
- `use_analytic=False` forces finite difference — used by the consistency tests and available as an
  escape hatch.
- The refiner (`refine.py`) is deliberately NOT changed: it needs Hessians on ANY PES (analytic test
  potentials, the ML surrogate) and M21 already cut its cost. Analytic Hessians are a
  certification-only, DFT-only optimization.

## Tests — `tests/atomistic_foundation/test_saddle_verify.py`

**Fast (no DFT):**
1. Dispatch: a PES with `.hessian` → `hessian_source == "analytic"`; `_Diatomic` (none) →
   `"finite-difference"`, still `n_negative == 1` on the saddle.
2. Agreement: a `_QuadraticPES` (`V = ½xᵀAx`, exact Hessian `A`) → analytic and finite-difference
   paths give identical `n_negative` and eigenvalues to `1e-5`. The analytic path carries no
   discretization error, so the tolerance is tight.
3. `use_analytic=False` forces finite difference even when `.hessian` exists.

**Slow (`@pytest.mark.slow`, the grounding — REQUIRED before trusting the path):**
4. `test_analytic_hessian_matches_fd_on_dft`: on water at b3lyp-d3/def2-tzvp, the analytic and
   finite-difference Hessians agree in their trans/rot-complement eigenvalues to `2e-3` Ha/Å². This
   is what proves gpu4pyscf's analytic Hessian includes the D3 and density-fitting contributions
   (both are in the finite-difference reference, since it differentiates the full gradient).
5. `test_analytic_certifies_rxn4_ts`: the committed reaction-4 verified TS, re-certified
   analytically, gives the SAME verdict — `n_negative == 1`, reaction mode `< -0.3` (FD gave
   `-0.460`). The end-to-end regression on a real 26-atom saddle.

## Honest-reporting rules (binding)

- Certification is the one verdict this project does not approximate. The analytic path is trusted
  ONLY after tests 4–5 pass; until then `hessian_source` makes the switch auditable, and a mismatch
  is a blocker, not a tolerance to widen.
- If gpu4pyscf's analytic Hessian is found to omit a contribution (e.g. dispersion) and disagrees
  with finite difference, the honest outcome is to keep `use_analytic=False` as the default and
  report the gap — NOT to loosen the agreement tolerance until it passes.

## OUTCOME (2026-07-21): the analytic path is REJECTED — and that is the deliverable

Validation refuted the premise. gpu4pyscf 1.7.4's analytic DFT Hessian **violates translational
invariance**, an identity that is exactly zero for any correct Cartesian Hessian:

| system | ‖H·t‖∞ (Ha/Å²) | consequence |
|---|---|---|
| water, 3 atoms | 4.6e-3 | masked — all curvatures ≥ 0.58, no sign flips; eigenvalues agreed with FD to 0.13% |
| **reaction-4 TS, 26 atoms** | **0.29** | **16 spurious negative modes** where FD gives exactly 1 |

Diagnosis, in the order it was established:
1. **Not the reshape.** The chosen `[i,j,a,b] → [3i+a,3j+b]` convention gives `‖H−Hᵀ‖ = 2e-11`; the
   alternative gives `2.0`. Ordering is correct.
2. **Not dispersion.** `disp=None` reproduces the 16 negative modes identically (−0.49512 vs
   −0.49525). The hypothesis was tested and refuted, not assumed.
3. **A missing contribution**, almost certainly exchange-correlation grid response (the integration
   grid is atom-centred, so it moves with the nuclei; omitting that term breaks exactly this
   identity, and the violation grows with grid size / atom count).

> ⚠️ **CORRECTED 2026-07-30 (M25).** Point 3 named the right term and drew the wrong conclusion.
> gpu4pyscf implements the grid-response term; it is off by default (`Hessian.grid_response = False`
> in `gpu4pyscf/hessian/rks.py`) and we never set it. With it on, ‖H·t‖ is 3.6e-11 Ha/Bohr² on water
> and 3.5e-07 Ha/Å² on the 26-atom TS, `n_negative` is 1, and all four stored TSs re-certify
> unchanged at 3.2–5.6 min. Everything below about the analytic path being *unusable* is void; the
> guard and the fallback machinery are kept as a tripwire. The ablation that settles it (HF is clean
> at 1e-11 with and without DF; the violation is bit-identical DF vs 4c-ERI and converges away with
> grid level) is in `docs/results/2026-07-30-analytic-hessian-grid-response.md`.

The error (4.6e-3 … 0.29 Ha/Å²) exceeds the ~1e-3 resolution mode counting requires, **at every size
tested** — water only looked fine because it has no near-zero modes to flip. So the analytic Hessian
is unusable for certification here, independent of system size.

**What ships instead: a guard.** `hessian_matrix` checks the sum rule and raises
`AnalyticHessianUnreliable`; `classify_stationary_point` catches it, falls back to finite difference,
and records `hessian_source = "finite-difference (analytic rejected: …)"` so the rejection is visible
in every result. If a future backend supplies the missing term, the guard passes and the fast path
switches on by itself — no code change.

**Why this was worth doing anyway.** Wiring the analytic Hessian without validating it would have
made reaction 5's certification report 16 negative modes on a genuine TS. Given that reaction 4 cost
hours chasing soft modes at the 1e-3 level, that corruption would have been extremely expensive to
diagnose — and could have produced a wrong published verdict. The cost of the negative result was
~1 h; the cost of missing it was not bounded.

## Acceptance (as met)
Fast tests pass; four slow DFT tests pass, asserting the *grounded* behaviour: the sum-rule helper
detects a broken Hessian, the analytic path is rejected on both water and the 26-atom TS, and the
classifier falls back visibly while still producing the correct verdict. Certification stays on
finite differences; the h-sweep for soft modes remains necessary.

## Out of scope (deferred)
Analytic Hessian inside the refiner (stays finite-difference / Bofill, PES-agnostic); analytic
Hessians for the ML surrogate (autodiff, a separate path); frequency/thermochemistry (needs masses).
