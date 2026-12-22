# The conformer-ensemble stage on the NN surface: the screen transfers, the ranking does not

**Date:** 2026-08-06 · **Design:** pre-registered in
`docs/superpowers/specs/2026-08-04-delta-learning-study-design.md` (gates G7–G10, with two dated
amendments, each declared before the results they govern) · **Closes:** the standing limitation of
`2026-08-05-nn-pipeline-finds-holdout-ts.md` — *"the ensemble stage still runs on DFT"*.

The conformer-ensemble stage is not optional in this project: single-conformer barriers overestimate
by 0.20–0.47 eV across the four vendor reactions, and reaction 6's connecting TS was **only ever
found by this stage** — the drive stage (DFT and NN alike) lands an index-2 candidate. It is also
the pipeline's most expensive stage, measured from the audit logs:

| reaction | 5 samples refined + classified | champion IRC/h-sweep verification | **classical total** |
|---|---|---|---|
| rxn 6 (33 atoms) | 16.2 GPU-h (`audit_567.log`, 11 919 → 70 128 s) | 6.0 GPU-h (s0 + s4, `champions.log`) | **22.2 GPU-h** |
| rxn 7 (33 atoms) | 11.5 GPU-h (70 128 → 111 543 s) | 3.4 GPU-h (s0) | **14.9 GPU-h** |

Input to the stage is identical in both worlds: the five RitS samples, generated from endpoints by an
external model. Nothing about any certified TS enters the NN stage; rxn 6 runs on the leave-one-out
fold that excludes all rxn 6 data, rxn 7 on the primary Δ-model that excludes all rxn 7 data.

## What the NN surface can and cannot do (measured, and it changed the design twice)

**Geometry: excellent.** Bofill refinement of all five samples on the corrected surface lands
0.10–0.36 Å (rxn 7) and 0.15–0.27 Å (rxn 6, for the three samples DFT ever converged) from the
classical DFT landing of the *same sample*. Cost: 186 s and 102 s respectively, zero DFT.

**Hessian index: unusable — and the Δ-correction is why.** At `neg_tol = 1e-3` Ha/Å² the NN calls
those same landings `n_neg = 4…12` where DFT says 1 or 2. The h-sweep × surface separation (P9d)
isolates the cause:

| surface | geometry | λ₁ across h = 0.005 → 0.05 | `n(λ < −1e-3)` |
|---|---|---|---|
| Δ-corrected | relaxed reactant | **−0.540 → −0.005** (h-dependent by 100×) | 5 → 3 |
| Δ-corrected | DFT-certified champion s4 | −0.130 → −0.118 (stable), small modes −0.092 → −0.024 | 10 → 8 |
| raw AIMNet2 | relaxed reactant | −0.0026 → −0.0040 (h-independent) | 2 → 3 |
| raw AIMNet2 | DFT-certified champion s4 | −0.1034 → −0.1032, then −0.0074, −0.0013 | 3 |

**The Δ-correction improves gradients and degrades curvature.** It is trained on energies and forces
and never on second derivatives; at scale −0.009 its roughness dominates the Hessian, and the
h-dependence is the signature of finite differences reading *gradient roughness* rather than
curvature. Raw AIMNet2's Hessian is h-stable and its dominant mode is roughly right (−0.103 vs the
DFT channel's −0.126), but even it carries two spurious soft negatives at a certified index-1 point.
**No index screen on either surface is trustworthy at the 0.01 Ha/Å² level.** What *is* stable on
both surfaces is the **dominant** eigenvector — which is why the drive-stage Bofill refinement works:
mode following needs the eigenvector, not the index.

So the stage was redesigned (amendment, declared before it ran) to do only what the surface can do:
**no NN index screening at all** — refine all five samples, screen them on **connectivity** using the
dominant mode, rank the survivors, and let DFT do every index certification. That is the project's
standing division of labour, arrived at here by measurement rather than by assertion.

## Result 1 — the connectivity screen transfers (rxn 6, G7 PASS)

Displace ±0.30 Å along the dominant NN mode, relax free on the NN surface to `fmax = 0.002`, apply
the classical stage's fingerprint criterion (`champions.py`) verbatim. 118 s, zero DFT:

| sample | NN barrier | dominant NN mode | NN screen | DFT truth |
|---|---|---|---|---|
| s0 | +0.507 | −0.0496 | **REJECTED** (both sides fall to the product side) | `n_neg = 1`, **+0.873 eV** — a certified *conformer* saddle that connects nothing |
| s1 | +1.298 | −0.0624 | REJECTED | `n_neg = 2`, +1.107 |
| s2 | +2.824 | −0.0875 | REJECTED | never converged on DFT |
| s3 | +9.590 | −1.2373 | connects (implausible energy) | never converged on DFT |
| **s4** | **+0.804** | **−0.1281** | **RETAINED** | `n_neg = 1`, **+0.892 eV — the reaction TS** |

This is the whole point of the stage. **Ranking by barrier picks s0, which is wrong**: it is a
genuine index-1 saddle at a *lower* barrier that does not connect the reaction. The classical
pipeline needed two full DFT champion verifications (10 192 s + 11 423 s = 6.0 GPU-h) to establish
that; the NN screen reproduced the same discrimination in 118 s at no DFT cost, on a fold that had
never seen rxn 6. After the declared 3 eV plausibility filter removes s3, **exactly one geometry
reaches DFT**.

DFT acceptance of that one geometry: converged in **1 step / 2 SCF solves**, certified
**`n_negative = 1`** (analytic Hessian, reaction mode −0.0678), landing **0.118 Å** from the
classical champion, **689 s total**.

**Cost: 689 s + 304 s of NN work vs 22.2 GPU-h classical — ≈80×, G10′ PASS**, at an unchanged
certification standard.

## Result 2 — the ranking does not transfer (rxn 7)

All five rxn 7 samples are DFT-certified index-1 saddles of this reaction, and the NN screen passes
all five — correct, and a clean negative control for Result 1 (the screen is not simply rejecting
things). But the NN *orders* them wrongly:

| sample | NN barrier | **DFT from the NN landing** | classical DFT | RMSD to the classical landing | DFT cost |
|---|---|---|---|---|---|
| **s0** | +1.191 (NN rank 2) | **+1.319 eV, `n_neg = 1`** | +1.291 (**the champion**) | 0.102 Å | 2 steps, 3 SCF |
| s1 | +1.721 | +1.807, `n_neg = 1` | +1.772 | 0.169 Å | 1 step, 2 SCF |
| s2 | +1.110 (**NN rank 1**) | +1.509, `n_neg = 1` | +1.487 | 0.099 Å | 1 step, 2 SCF |
| s3 | +2.063 | +2.292, `n_neg = 1` (mode −0.0037) | +1.330 | 0.401 Å — **a different, much softer saddle** | 2 steps, 3 SCF |
| s4 | +1.232 | +1.491, `n_neg = 1` | +1.480 | 0.068 Å | 1 step, 2 SCF |

NN order: s2 < s0 < s4 < s1 < s3. DFT order: **s0** < s4 < s2 < s1 < s3. The NN would have shipped
s2 — a real TS conformer, but 0.20 eV too high. Because DFT certified *every* survivor, the
classical champion s0 was recovered anyway: **+1.319 eV vs the classical +1.291 — +1.298 once
refined to the classical stage's own tolerance, a residual gap of 0.007 eV — G8′ PASS**, for
**24 SCF solves and 7 539 s** against the classical stage's 14.9 GPU-h.

Two by-products worth recording. Four of five DFT refinements from an NN landing converged in
**1–2 steps** — the pre-refinement is what makes certifying all five affordable. And s3, the worst
NN landing (0.363 Å), refined into a *different* stationary point 0.401 Å away with an almost-flat
reaction mode: a pre-refined seed is not a guarantee of the same saddle, only a cheap one, which is
precisely why the index verdict stays with DFT.

The NN's barrier errors (0.1–0.4 eV) are larger than the conformer gaps that decide a champion
(0.04–0.2 eV), so the champion cannot be chosen on the NN surface. This is a boundary of the same
kind as the leave-one-out span boundary, found the same way: by measuring rather than assuming.

## The stage as it should be run, and what it costs

1. Refine all RitS samples on the corrected NN surface — replaces 5 cold DFT refinements.
2. Screen on connectivity using the dominant NN mode — replaces every DFT IRC verification.
3. Drop implausible landings (NN barrier > 3 eV).
4. **DFT certifies every survivor**; the champion is the lowest *certified* connecting barrier.

The saving comes from steps 1–2, not from certifying fewer points — and it is large because a
pre-refined seed collapses the DFT refinement to 1–2 steps.

| reaction | NN work (refine + screen) | DFT accepted | DFT cost, as measured | **stage total** | classical | **speedup** |
|---|---|---|---|---|---|---|
| rxn 6 | 304 s | 1 geometry | 5 SCF, 1 387 s | **0.47 GPU-h** | 22.2 GPU-h | **≈47×** |
| rxn 7 | 167 s | 5 geometries | 24 SCF, 7 539 s | **2.14 GPU-h** | 14.9 GPU-h | **≈7×** |

Both DFT columns are the *measured* two-pass cost — an acceptance run at `fmax_tol = 0.02` plus the
tightening run to 0.005 — because that is what was actually spent. A production run refining once to
0.005 would do it in one pass; the per-landing evidence is that 5 of 6 needed a single extra step,
so the single-pass cost is roughly two thirds of the above (rxn 7 ≈ 12×). **The measured numbers are
the claim; the single-pass figure is an estimate and labelled as one.**

The two ratios differ for a reason that is itself the result: rxn 6's screen eliminated four of five
candidates *correctly*, so DFT saw one geometry; rxn 7's five candidates are all genuine saddles, so
all five had to be certified. **The floor of the method is therefore rxn 7's ≈7×** — the saving that
survives even when the screen rejects nothing, and it comes entirely from pre-refinement.

Combined with the drive stage's ≈33× (`2026-08-05-nn-pipeline-finds-holdout-ts.md`), a complete
in-span reaction — endpoints to certified ensemble champion — costs **≈2.3 GPU-h against
≈21.3 GPU-h** all-DFT for rxn 7, the reaction where both stages were measured end to end: **≈9×**.

## Honest scope

- The NN cannot count Hessian eigenvalues and cannot rank conformers. Both are now measured, with
  the mechanism identified for the first (the Δ-correction's curvature roughness).
- The barriers accepted at the drive stage's `fmax_tol = 0.02` sit systematically above the
  classical stage's, which refined to 0.005 — rxn 6 by 0.094 eV, rxn 7 by 0.011–0.035 eV. **Tested,
  not assumed:** continuing the *same* refinement to 0.005 (1–2 steps for 5 of 6 landings) closes it
  everywhere:

  | landing | at `fmax_tol` 0.02 | at 0.005 | classical | residual gap | RMSD to classical |
  |---|---|---|---|---|---|
  | rxn 6 s4 | +0.986 | **+0.903** | +0.892 | **+0.011** | 0.118 → 0.067 Å |
  | rxn 7 s0 (champion) | +1.319 | **+1.298** | +1.291 | **+0.007** | 0.102 → 0.083 Å |
  | rxn 7 s1 | +1.807 | +1.768 | +1.772 | −0.004 | 0.169 → 0.150 Å |
  | rxn 7 s2 | +1.509 | +1.498 | +1.487 | +0.011 | 0.099 → 0.082 Å |
  | rxn 7 s4 | +1.491 | **+1.480** | +1.480 | **0.000** | 0.068 → 0.049 Å |
  | rxn 7 s3 | +2.292 | +2.207 | +1.330 | **+0.877** | 0.401 → **0.509 Å** |

  Five of six were tolerance: the residual gap is ≤ 0.011 eV, and one reproduces the classical
  barrier exactly. **s3 was not** — tightening moved it *further* from the classical landing,
  confirming a genuinely different stationary point rather than an under-converged one. That is the
  test doing its job in both directions.
- Two reactions, one level of theory, gas phase. The screen's criterion is the vendor atom map's
  fingerprint; it inherits that map's correctness.

## Gate summary

| gate | claim | verdict |
|---|---|---|
| **G7** | the NN connectivity screen rejects rxn 6's non-connecting s0 and retains s4 | **PASS** (and it is the only thing that could have) |
| **G8** | NN champion ≤ 0.6 Å from the classical champion | **PASS** rxn 6 (0.153 Å) / **FAIL** rxn 7 (ranking, not search) |
| **G8′** | the classical champion is in the certified set and wins it | **PASS** both (+0.903 vs +0.892; +1.298 vs +1.291) |
| **G9** | each survivor certifies in ≤ 10 DFT steps | **PASS** (1–2 steps, 6/6 landings) |
| **G10′** | NN-fed stage < ½ the classical stage's DFT | **PASS** (≈47× and ≈7×) |
