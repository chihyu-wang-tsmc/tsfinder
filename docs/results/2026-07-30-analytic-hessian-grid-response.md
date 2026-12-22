# The analytic Hessian was never broken — we had left the grid response off

**2026-07-30 (M25).** The fast certification path, rejected on 2026-07-21 as an upstream bug and
reported as one, works. The cause was a default flag on our side of the API. Turning it on
reproduces every published certification and cuts certification from ~16 min to ~3 min per
transition state — and removes the finite-difference step size `h` from the verdict entirely.

> **The claim.** With XC grid response enabled, gpu4pyscf's analytic Hessian satisfies translational
> invariance to 3.5×10⁻⁷ Ha/Å² on a 26-atom system and reproduces the finite-difference mode count
> on all four stored transition states (26–33 atoms), at 3.2–5.6 min against 16+ min.

## What we got wrong

On 2026-07-21 the analytic Hessian on the reaction-4 TS gave **16 negative eigenvalues** where
finite difference gave **1**. The sum rule `H·t = 0` was violated by 0.29 Ha/Å². We ruled out the
reshape convention (‖H−Hᵀ‖ = 2e-11) and dispersion (`disp=None` identical), hypothesised a missing
XC grid-response term, shipped a guard, and filed
[gpu4pyscf#842](https://github.com/pyscf/gpu4pyscf/issues/842).

The hypothesis was half right and the conclusion was wrong. There *is* a grid-response term at
issue — but gpu4pyscf implements it, behind `Hessian.grid_response`, which defaults to `False`
(`gpu4pyscf/hessian/rks.py`). We never set it.

The ablation that should have been run before filing (water, B3LYP/def2-TZVP, `max|H·t|` in
Ha/Bohr², exact value 0):

| case | max\|H·t\| | |
|---|---|---|
| RHF / DF | 7.4873e-11 | ok |
| RHF / 4c-ERI | 6.0784e-12 | ok |
| B3LYP / 4c-ERI | 1.2827e-03 | violated |
| B3LYP / DF | 1.2827e-03 | violated — **bit-identical** to 4c-ERI |
| B3LYP / DF, `grid_response=True` | 3.6139e-11 | **ok** |

Two independent errors in the filed report, both visible in one table:

1. **Density fitting was innocent.** Both Hartree–Fock paths are clean at 1e-11, and DF and
   4-center ERI violate by the same number to the last digit. The issue title said "DF-RKS".
2. **Nothing was missing.** The violation converges away with the grid, which a missing derivative
   would not:

| grid level | `grid_response=False` | `grid_response=True` |
|---|---|---|
| 3 (gpu4pyscf default) | 1.2827e-03 | 3.6139e-11 |
| 5 | 8.6701e-06 | 5.6240e-11 |
| 7 | 8.2207e-07 | 5.6853e-11 |

It sits entirely in the static second derivative, not the CPHF response (partial 1.2830e-03;
total − partial 6.9e-07), consistent with a quadrature effect rather than a response-equation bug.

## Why a fixed grid breaks translational invariance

Not a numerical accident, and worth stating in one line because it is the reason to never treat the
sum rule as a tolerance to be widened. A DFT energy evaluated on a grid held fixed while the nuclei
move is **not** a translation-invariant function of the nuclear coordinates: translate the molecule
and the basis functions move while the quadrature points do not, so the quadrature error changes.
Its second derivative therefore does not annihilate uniform translations, and the residual is
exactly the size of that quadrature error — 1e-3 Ha/Bohr² at the default grid level. Enabling grid
response differentiates the *moving* grid, restoring the invariance identically.

At three atoms 1e-3 Ha/Bohr² is a curiosity. At 26 atoms it is 0.29 Ha/Å² spread across a
78×78 matrix, and the softest modes of a transition state live at 1e-4–1e-3 Ha/Å². That is the
whole story of the 16-versus-1: the error is not large compared to a bond stretch, it is large
compared to the thing being counted.

## Acceptance: all four stored transition states, through the shipped path

`classify_stationary_point` → `DFTPES.hessian` → `hessian_matrix`, compared against the published
finite-difference spectra. `hessian_source` is printed because a tripped guard falls back silently
to finite differences, which would make the timing meaningless.

| system | atoms | source | n_neg (published) | max dev, 6 softest | wall |
|---|---|---|---|---|---|
| rxn4 TS | 26 | analytic | **1** (1) | 4.9e-04 | 194 s |
| rxn5 TS | 27 | analytic | **1** (1) | 5.0e-04 | 144 s |
| rxn6 candidate | 33 | analytic | **2** (2) | 2.0e-04 | 339 s |
| rxn7v TS | 33 | analytic | **1** (1) | 8.5e-04 | 336 s |

4/4 verdicts reproduced, including rxn6, whose spectrum carries genuinely soft modes
(−3.2e-03, −8.1e-04, −1.2e-04) and is where a slightly-wrong Hessian would surface first.

Agreement in the soft region is 2e-04–8.5e-04 Ha/Å², i.e. below `neg_tol = 1e-3` but not far below.
That is not analytic-Hessian error: the finite-difference reference carries its own O(h²) truncation
at h = 0.01 Å, and the analytic Hessian is the more accurate of the two. It does mean the two
methods are **not** interchangeable at the 1e-4 level, so a mode within ~5e-4 of zero remains
unresolved by either — the honest reading is that analytic removes the `h` ambiguity, not that it
makes soft modes free.

## What this buys

| | before (finite difference) | after (analytic) |
|---|---|---|
| 26-atom certification | 966 s (156 gradient solves, 4 workers + MPS) | 194 s — **5.0×** |
| 33-atom certification | ~30 min | ~5.6 min |
| soft-mode case (h-sweep at 4 step sizes) | ~64 min | 194 s — **~20×** |
| step-size ambiguity | O(gradient noise / h), the thing that cost hours on rxn 4 | gone |

The h-sweep row is the real one. The discipline rule — *any mode near the 1e-3 threshold must be
re-measured at four step sizes* — exists solely because finite differences have an `h`. An analytic
Hessian has no `h`, so the sweep is not merely faster, it is unnecessary. The rule stays on the
books for the finite-difference fallback path.

## Changes

- `ts_finder/method/hessian.py`: `hobj.grid_response = True` when the backend object has it
  (Hartree–Fock has no grid and no such attribute).
- The sum-rule guard **stays**, demoted from gate to tripwire. It costs one matrix-vector product
  and it is the only diagnostic that caught the 16-vs-1 failure — every other check the Hessian
  passed. A backend regression, an unsupported `grid_response` path, or a too-coarse grid would all
  land here first, and falling back to finite differences is correct in all three cases.
- `tests/atomistic_foundation/test_saddle_verify.py`: the two tests that asserted the analytic
  Hessian *must be rejected* now assert it is accepted and reproduces the rxn4 certification. The
  visible-fallback test is driven by an injected `AnalyticHessianUnreliable` instead of by a real
  backend, since no supported GPU configuration produces one any more.
- `atomistic_foundation/saddle/verify.py`: `try_analytic_hessian`, the shared latched dispatch.
- `atomistic_foundation/saddle/refine.py`: `_exact_hessian` dispatch, `use_analytic` flag,
  `hessian_source` on `RefineResult`.

## M26: the refiner is the other consumer

Certification builds one exact Hessian. A refinement walk builds several — every step by default,
every k-th step with Bofill (M21) — and it was hard-wired to finite differences for two reasons:
an ML PES has no analytic Hessian, and the DFT one was refused. The second reason is gone, so
`refine_saddle` now dispatches per-PES exactly as the classifier does, with `use_analytic=False` to
force the old path and `hessian_source` on the result recording what was actually used.

That makes the refiner's dominant per-exact-step cost 194 s instead of 966 s on 26 atoms. It also
changes the Bofill trade-off: `hessian_recompute=k` exists because exact Hessians were 5× more
expensive than they now are, so on DFT the honest default may be smaller `k` (fresher Hessians,
fewer stalls) rather than larger. Not re-tuned here — that needs a real 26-atom walk to measure,
not an argument.

**One measured cost, and the latch it forced.** A refused analytic Hessian is not free: on the CPU
PySCF backend, 5-atom SiHCl₃/def2-SVP, one refusal costs **121 s** (violation 1.42e-02 Ha/Å² — CPU
PySCF has no working grid-response path for Hessians, confirming the water result). Asking again at
every geometry would add that to every exact Hessian of every walk, and the classifier was already
paying it on every CPU certification. So refusal is now **latched onto the PES object**
(`try_analytic_hessian` in `verify.py`, shared by both callers): asked once, remembered, and the
`hessian_source` string keeps saying `finite-difference (analytic rejected: …)` on every later call
so a refused backend never reads like one that simply has no analytic Hessian.

The latch is deliberately one-way. A PES refused once uses finite differences for the rest of its
life even if some later geometry would have passed. That is the safe direction — finite differences
are the trusted path — and it is visible rather than silent.

## Upstream

[gpu4pyscf#842](https://github.com/pyscf/gpu4pyscf/issues/842) corrected in a public comment and
closed as not-a-bug, with the full ablation. One constructive point was left: `grid_response`
deserves a line in the Hessian documentation, since the default silently costs translational
invariance at ~1e-3 Ha/Bohr², and a docs PR was offered.

For reference, CPU PySCF at the same theory and grid gives the same 1.2827e-03, and setting
`grid_response = True` on its Hessian object does not change the number. gpu4pyscf is the
implementation that has the working path.

## Ledger

- **Prediction, 2026-07-24** (`acceleration-roadmap.md`, Tier 2): "if fixed upstream, certification
  drops from ~54 min to ~2 min and the M22 guard re-enables the path automatically." The mechanism
  was misattributed (nothing needed fixing upstream) but the payoff estimate was right to within a
  factor of ~2 (194 s measured), and the guard did re-enable the path automatically once the
  Hessian became correct. **Counted as a hit on the magnitude, a miss on the cause.**
- **Diagnosis, 2026-07-21**: "backend is missing a contribution." Wrong. The correct move was
  available and cheap — the HF-vs-DFT ablation is 30 seconds of GPU time and would have pointed at
  the XC quadrature immediately, and reading the `Hessian.__init__` we were calling would have
  finished the job. Filing before ablating cost nine days of a 5× speedup and a public retraction.
  **The reusable rule: before blaming a library, enumerate its knobs on the failing path.**
