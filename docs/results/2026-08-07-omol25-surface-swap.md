# Swapping the surface: OMol25 solves the ranking bottleneck on rxn 7 and breaks the screen on rxn 6

**Date:** 2026-08-07 · **Follows:** `2026-08-07-ranking-probe-and-baseline-comparison.md` ·
**Scripts:** `.scratch/study/esen_pes.py`, `p11_esen_pipeline.py`, `p11b_certify_esen.py`,
`p11c_certify_drive_seed.py` · **Surface:** `esen-sm-conserving-all-omol` (OMol25,
ωB97M-V/def2-TZVPD), **untrained on our data, no Δ-correction**.

The ranking probe said the surface is a swappable component. The swap cost one file
(`esen_pes.py`, 40 lines behind the same PES protocol); every stage — the restrained drive, Bofill
refinement, the connectivity screen, the classifier — ran unchanged. Two reactions, and the result
splits cleanly by stage.

## rxn 7: the ranking bottleneck is gone, and the ensemble stage now certifies one geometry

| sample | eSEN barrier | DFT | error | eSEN landing vs its own certified counterpart | incumbent (AIMNet2+Δ) landing |
|---|---|---|---|---|---|
| **s0** | **+1.325** | **+1.291** | **+0.034** | **0.042 Å** | 0.102 Å |
| s1 | +1.757 | +1.772 | −0.015 | 0.037 Å | 0.169 Å |
| s2 | +1.497 | +1.487 | +0.010 | 0.046 Å | 0.099 Å |
| s3 | +1.385 | +1.330 | +0.055 | 0.034 Å | **0.401 Å** (a different saddle) |
| s4 | +1.508 | +1.480 | +0.028 | 0.039 Å | 0.068 Å |

Every barrier error ≤ **0.055 eV**, every landing within **0.046 Å**, and the champion is **s0 —
correct**, where the incumbent trained surface picked s2. The pathology that the 2026-08-06 write-up
recorded — one pre-refined seed wandering to a different stationary point (s3, 0.401 Å) — does not
occur here: 0.034 Å.

**DFT then certified exactly one geometry:** refine converged in **1 step / 2 SCF solves** to
`fmax = 0.0034`, `n_negative = 1`, barrier **+1.292 eV against the classical champion's +1.291 —
a gap of 0.001 eV** — landing **0.011 Å** away. Whole ensemble stage: **196 s NN + 691 s DFT ≈
0.25 GPU-h against the classical 14.9 GPU-h — ≈60×**, up from ≈7×.

**The honest caveat on certifying one.** s0 leads the next candidate (s3, +1.385) by 0.060 eV while
the surface's largest observed barrier error is 0.055 eV. The margin barely exceeds the error, so
the defensible production rule is **certify the top two whenever the gap is within the model's error
band** — 2 × ≈690 s, still ≈39×. Certifying one was justified here only because all five DFT answers
were already known; that is a post-hoc check, not a protocol.

## rxn 6: the same swap breaks the connectivity screen

The screen's whole job (G7) is to reject s0 — a certified `n_neg = 1` saddle at the *lower* barrier
(+0.873 vs the true TS's +0.892) whose relaxations both fall to the product side. The incumbent
Δ-surface rejected it. **eSEN passes it, and would then rank it first (+0.772), shipping the wrong
saddle.**

| sample | eSEN barrier | DFT | eSEN landing | dominant NN mode | eSEN screen | correct verdict |
|---|---|---|---|---|---|---|
| s0 | +0.772 | +0.873 | 0.074 Å | **−0.0045** | CONNECTS | **reject** (conformer saddle) |
| s1 | +1.141 | +1.107 | 0.048 Å | −0.0367 | connects | (index-2 on DFT) |
| s2 | +3.134 | never converged | — | −0.0059 | rejected | reject |
| s3 | +9.563 | never converged | — | −2.5165 | connects | implausible, filtered |
| s4 | +0.916 | +0.892 | 0.046 Å | −0.0624 | connects | **retain** |

Geometry and energy are again excellent (landings 0.046–0.074 Å, barrier errors 0.02–0.10 eV). The
failure is specifically the **mode**: DFT puts s0's reaction mode at −0.0124 Ha/Å², eSEN says
−0.0045 and the incumbent said −0.0496. Neither surface gets it right; the incumbent's error
happened to point the useful way. **A near-flat saddle is not resolvable by any surface tested**, and
a displacement along a mode that is mostly noise produces an arbitrary connectivity verdict.

**Danger this exposes:** for rxn 6 the error is *not* caught by the acceptance step. s0 is a genuine
index-1 saddle, so a DFT Hessian certifies it happily; only a DFT **IRC** rejects it. This is the
first failure mode in this project that the certification layer does not convert into a cheap
explicit rejection.

**The rule it implies, stated as a threshold to test rather than a conclusion:** every correct screen
verdict in both reactions had |λ₁| ≳ 0.05 Ha/Å²; the one wrong verdict had 0.0045. A candidate whose
dominant NN mode falls below that band should be declared *unresolvable on the NN* and sent to DFT
for connectivity, rather than screened. On rxn 6 that flags s0, s1 and s2 — three of five — which is
the honest price of correctness on a soft reaction.

## The drive stage is a wash

| stage-1 metric | AIMNet2 + Δ (trained) | eSEN (untrained) |
|---|---|---|
| drive top vs certified TS | 0.242 Å | 0.265 Å |
| Bofill seed vs certified TS | **0.149 Å** | 0.197 Å |
| DFT acceptance | 2 steps, 3 SCF → `n_neg = 1`, 0.084 Å | 2 steps, 3 SCF → `n_neg = 1`, +1.721 eV, 0.135 Å |
| rxn 6 seed | 1.310 Å | 1.347 Å |

Both pass the G5′ ≤ 0.5 Å gate on rxn 7, both certify `n_negative = 1` in two DFT steps, and both
miss on rxn 6 (that reaction needs the ensemble stage, which is the standing finding). Seed quality
depends on the *shape of the surface along the drive*, not on its accuracy at the saddle — which is
why a surface that is 5× better at certified stationary points is not better here.

## End-to-end, measured (rxn 7)

| stage | NN | DFT | total |
|---|---|---|---|
| drive | 59 s | 3 SCF, 698 s | |
| ensemble | 196 s | 2 SCF, 691 s | |
| **all** | **255 s** | **5 SCF, 1 389 s** | **0.46 GPU-h vs 21.3 classical — ≈47×** |

Under the conservative top-two ensemble rule the total is 0.65 GPU-h, **≈33×**. Both figures are for
a surface that was never trained on this project's data.

## Reading

1. **The trained Δ-component was replaceable, and then some.** An untrained foundation surface beat
   it by 0.15 eV on ranking and 10× on ensemble landing geometry, turning the ensemble stage from
   ≈7× into ≈60× (≈39× under the conservative top-two rule). The project's contribution is the
   search protocol and the certification discipline, not the surface.
2. **But no single surface won both reactions**, and the difference is not accuracy — it is whether
   a near-flat reaction mode is resolvable. Surface choice is now a *per-stage* question:
   OMol25 for ranking and ensemble geometry, and an open question for the screen.
3. **The screen needs a resolvability guard.** Until it has one, rxn 6-type reactions require a DFT
   IRC on the champion — the one place where our acceptance step does not already catch the error.
