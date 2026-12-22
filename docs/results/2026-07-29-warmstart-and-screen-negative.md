# Two acceleration candidates measured and rejected (M24 warm-start; Bofill index screen)

**Date:** 2026-07-29. Both ideas survived design review and profiling; both failed validation.
Code ships with the mechanisms present but OFF/informational, docstrings carrying the measurements.

## M24: SCF warm-start for FD-Hessian displacements — REJECTED

| measurement | value |
|---|---|
| cold-vs-cold eigenvalue repeatability | 4.6e-7 (deterministic baseline) |
| **warm-vs-cold deviation** | **8.6e-4 — ~2000× baseline** |
| wall speedup | **1.12×** (profiling had suggested ~1.5–1.7×) |

The disqualifier is where the error lands: 8.6e-4 sits at the 1e-3 `neg_tol` scale that negative-mode
counting decides on — warm-starting can flip exactly the soft-mode verdicts certification exists to
make. An optimisation intended to speed certification would corrupt certification. The speedup was
also 4× smaller than profiled (gradient evaluation + per-solve overhead dominate; the saved SCF
iterations were partially eaten by MPS contention).

## Bofill final-spectrum screen — REJECTED as a filter

Validation on a *known certified* TS conformer (rxn4 s1): the free Bofill-updated end-of-refine
spectrum reported **n_neg=4** (three spurious soft negatives, −0.009-scale — M21's documented drift
mode) where the exact Hessian gives **n_neg=1**. A "discard n_neg≥3 without certifying" rule would
have discarded a genuine TS. The screen errs in the unacceptable direction; `final_spectrum` stays
as an informational field only.

## Ledger note

Two "certain wins" (my words) went 0-for-2 under validation, caught before touching any certified
number. Current honest state of the certification-acceleration ladder: upstream analytic-Hessian fix
(waiting), learned index predictor (needs data), warm-start (rejected), free screen (rejected).
Certification remains full-price — and remains the moat precisely because it is.
