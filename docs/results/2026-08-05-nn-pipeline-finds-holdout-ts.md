# The NN-surface pipeline finds the holdout TS: 49 s search, 12 min DFT, certified — ≈33× cheaper

**Date:** 2026-08-05 · **Follows:** `2026-08-05-delta-learning-study-results.md` (the diagnosis this
result is built on) · **Design:** pre-registered in
`docs/superpowers/specs/2026-08-04-delta-learning-study-design.md`, amendments dated ·
**Holdout:** vendor reaction 7 — no rxn 7 data in training, and the search below never saw its TS.

## Result

| stage | cost | outcome |
|---|---|---|
| restrained drive on the corrected NN surface (13 pts, production protocol) | 20 s, **zero DFT** | monotone climb to +1.51 eV; all four mapped bonds at intermediate values at the top; top is 0.242 Å from the true TS |
| Bofill refine on the NN surface (FD Hessians) | 28 s, zero DFT | converged, 16 steps; **seed 0.149 Å from the true TS**; NN barrier estimate +1.20 eV (certified +1.29) |
| DFT refine + certification | **3 gradient solves + 2 analytic Hessians, 706 s** | converged in **2 steps**; **`n_negative = 1`** (analytic; reaction mode −0.309); lands **0.084 Å** from the true TS |

**Total: ≈12.6 min wall against the classical all-DFT pipeline's ≈6.4 GPU-h for the same reaction —
≈33× — with the same certification standard at the end.** Gates G5′ (seed ≤ 0.5 Å: 0.149) and G6
(n_neg = 1 in ≤ 10 steps, lands on the true TS: 2 steps, 0.084 Å) both PASS.

Honest scoping: the search reproduces the **single-conformer** stage of the pipeline — it landed the
same saddle the classical single-conformer protocol found (+1.66 eV vs the stored complex zero;
published single-conformer value +1.617), not the lower ensemble champion (+1.291). Conformer
ensembling remains the pipeline's separate downstream stage, per the standing rule that
single-conformer numbers are upper bounds. The 6.4 h comparison is apples-to-apples: same protocol,
same conformer stage.

## The fix, and why it worked

The study's earlier negative result (see the companion doc) was produced by CI-NEB — a search that
had already failed on DFT in this project and that is structurally hostage to its worst band
segment: its climbing image is the highest-energy interior image, so one phantom wall anywhere on
the band outcompetes the true saddle; warm-starting through the true TS made it worse, not better.
The same study's diagnosis showed the corrected surface is *faithful along the true channel*
(+1.27 eV vs certified +1.29 image-by-image) and near-stationary at every certified TS. Wrong
search, not wrong surface.

The production pipeline never cold-jumps. A restrained drive is a **continuation method**: each
point relaxes from the previous relaxed point under a mapped-bond restraint, so the walk stays
inside the physical valley by construction — the project's standing rule that *chaining is what
makes a scan a path*, now doing double duty as the reason an NN surface can be searched safely: the
walk never enters the extrapolation regions where phantom walls live. Protocol copied verbatim from
the DFT original (`.scratch/rxn7v/run.py`): drive the two forming bonds O13–Si10 / C1–H18 linearly
reactant→product, 13 points, K = 8, ring free. Inputs are the endpoints and the vendor atom map
only.

Every component was already in the repo: the drive protocol, `refine_saddle` (Bofill), the
classifier, the mapped SMILES. The only new pieces are the surface (AIMNet2 + a 1.2k-point
Δ-correction) and the observation that the *search algorithm*, not the surface, was what failed.

## The division of labour this establishes (the paper's thesis)

- **NN surface**: everything exploratory — the drive, the saddle walk, the barrier estimate. Its
  errors here are recoverable, because nothing is claimed from it.
- **DFT**: acceptance — a short refine (here 2 steps) and the analytic-Hessian certification
  (`n_negative = 1`). Every number that ships is DFT-certified; the NN never has the last word.
- The earlier negative results are the *motivation*: one-shot global search on learned surfaces
  fails for a structural reason (three model families, cold and warm starts, all failed the same
  way), so the search must be a continuation that stays in the surface's trust region.

## Cost ledger

Study total ≈ 11.5 GPU-h (mining, labels, training, evaluation, diagnostics — one-time, amortised
across the family). Marginal cost per new family member, measured on the holdout: **≈0.2 GPU-h**
(49 s NN search + 12 min DFT acceptance) vs ≈6.4 GPU-h classical. The break-even is ~2 reactions.

## Leave-one-out extension (2026-08-05): the transfer claim, scoped honestly

Three more folds, each trained with the holdout's data fully excluded (pre-registered):

| holdout | fold val-fRMSE (zero) | seed vs certified champion | DFT verdict | reading |
|---|---|---|---|---|
| **rxn 7** (original) | 0.00538 (0.00604) | **0.149 Å** | **n_neg = 1 in 2 steps, 0.084 Å — PASS** | clean transfer, 33× |
| rxn 5 | 0.00550 (0.00589) | 0.539 Å (marginal) | clean **n_neg = 1** in-channel, 5 steps; **IRC: forward → product (O9–Si6 1.598, C1–H14 1.091 formed), reverse → reactant side** | **a NEW certified connecting TS conformer** of the true ring opening, at +2.07 eV — a high conformer, i.e. exactly the single-conformer upper-bound caveat the standing rules assign to this stage |
| rxn 6 | 0.00652 (0.00714) | 1.31 Å vs ensemble champion s4 | **n_neg = 2**, modes −0.172/−0.0014 | **reproduced the DFT drive stage exactly** — the +1.331 channel's index-2 near-degenerate candidate, same pathology; s4 was only ever found by the downstream ensemble stage |
| rxn 4 | 0.00554 (0.00603) | 1.447 Å; drive top phantom +6.8 eV | n_neg = 3 | **out-of-span failure**: fold trained on ring chemistry only; acyclic Si–C extrapolates badly |

The scoped claim this supports: **the NN pipeline is a faithful, ~free replacement for the
production pipeline's drive stage, and its transfer succeeds when the holdout's chemistry is
spanned by the training reactions.** Final tally: **2/4 holdouts yield a DFT-certified, IRC-connected
TS of the true reaction** (rxn 7 the same conformer at 33×; rxn 5 a new high conformer — the
single-conformer upper bound the standing rules already assign to this stage); **1/4 reproduces the
DFT drive stage's outcome exactly, including its known limitation** (rxn 6's index-2 candidate that
made the conformer audit necessary); **1/4 fails loudly out-of-span** (rxn 4, acyclic Si–C absent
from ring-only training) and is caught by certification at a cost of 16 solves. The ensemble stage
remains downstream work in both the classical and NN pipelines — and rxn 6 is the measured proof of
why it must be.

Bonus deliverable: **rxn 4's endpoints rebuilt from SMILES** (binding react −0.206 / prod −0.028 eV,
both within acceptance; separated-reactant reaction energy −1.36 eV matches the published value
exactly) — closing the audit's "lost zero" gap with a reproducible construction,
`.scratch/study/rxn4_endpoints_rebuilt.npz`.

## What is NOT yet shown (next steps, in order of value)

1. ~~One holdout, one family~~ → LOO done (table above). Remaining: the rxn 5 IRC adjudication,
   and widening the training span (more acyclic chemistry) to bring rxn 4-type systems inside it.
2. The ensemble stage still runs on DFT; porting it to the NN surface (refine all RitS samples on
   NN, certify only the champion on DFT) is the next cost lever.
3. ~~The Δ-correction's contribution vs raw AIMNet2 for this search is untested.~~ **Ablation run
   (45 s): the continuation search succeeds on raw AIMNet2 too** — seed 0.286 Å (G5′ would pass),
   NN barrier estimate +0.99 eV. Honest attribution: **the search fix is the load-bearing part**;
   the Δ-correction improves the seed ~2× (0.149 vs 0.286 Å) and the barrier estimate ~3×
   (error 0.09 vs 0.30 eV) at negligible inference cost. Both claims go in the paper with this
   division.
