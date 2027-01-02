# Certified transition states from a foundation neural-network potential: continuation search, Δ-learning, and honest transfer boundaries for vendor-scale organosilicon reactions

**Draft v0.1 — 2026-08-05.** All numbers in this draft trace to committed results docs and
pre-registered gates (`docs/superpowers/specs/2026-08-04-delta-learning-study-design.md`); nothing
is reported that is not reproducible from the repository.

> **Correction, 2026-12-28. Rewrite before use.** The saddle this draft calls "a lower barrier that
> connects nothing" (rxn 6, s0) does connect reactant to product, at B3LYP
> (`docs/results/2026-08-13-packaged-pipeline-validation-and-rxn6-discrepancy.md`) and at ωB97X
> (`docs/results/2026-12-28-rxn3-s0-is-the-transition-state.md`), and it is the lower of the two
> transition states. The learned-surface screen that rejected it was therefore wrong, and the newer
> surface that passed it and ranked it first was right. The places that rest on it are marked in the
> Abstract, §6 and §8. They are marked and not rewritten, because what the paper argues instead is for
> the authors to decide.
>
> **Correction, 2026-12-31. Rewrite before use.** The introduction says that every published
> intermediate failed its first Hessian and that the stepwise mechanisms were retracted in full. The four
> structures did fail. For rxn 7 the mechanism was right all the same: its five-coordinate intermediate is
> a certified minimum, at B3LYP and at ωB97X, 0.162 eV below the structure that failed
> (`docs/results/2026-12-31-rxn4-goes-in-two-steps.md`). The place is marked in §1.
>
> **Correction, 2027-01-02. Rewrite before use.** rxn 6 goes through a five-coordinate intermediate too,
> certified at ωB97X and not tested at B3LYP. The way is a new one. Its highest point lies 0.047 eV below s0,
> so neither s0 nor s4 is the lowest transition state of that reaction
> (`docs/results/2027-01-02-rxn3-goes-in-two-steps.md`). The place is marked in §1.

## Abstract

Locating and certifying a transition state (TS) for a 26–33-atom gas-phase organosilicon
condensation reaction costs hours of DFT even with analytic Hessians on a modern GPU. Foundation
neural-network potentials promise to amortise that cost, but we show — across three model families
(a from-scratch equivariant model, a materials foundation model, and a molecular foundation model
with a Δ-learning correction) — that one-shot global TS search on a learned surface fails for a
structural reason: the search visits regions where the surface extrapolates, and a band algorithm
is hostage to its worst segment. Image-by-image diagnostics show the corrected surface is
simultaneously *faithful along the true reaction channel* (holdout barrier reproduced to 0.02 eV)
and *catastrophic off it* (phantom walls exceeding +14 eV on interpolated paths); climbing-image
NEB therefore fails from cold and warm starts alike. The fix is algorithmic, not architectural:
running the production **continuation search** (a restrained drive over the atom-mapped forming
bonds followed by Bofill refinement) on the same corrected surface finds a held-out reaction's TS
in 49 s with zero DFT, which DFT then accepts in two refinement steps and certifies as an index-1
saddle — a ≈33× reduction in per-reaction cost (0.2 vs 6.4 GPU h) at an unchanged certification
standard. The downstream conformer-ensemble stage ports as well, at ≈7–47×, but only after
measurement decides what the surface may be asked: its geometries are excellent and its dominant
Hessian eigenvector is reliable, while the Δ-correction's *curvature* is not (finite-difference
Hessians h-dependent by 100×, indices of 4–12 where DFT says 1) and its energy ranking inverts
conformer gaps of 0.2 eV. Screening on connectivity rather than on eigenvalue counts, on a fold that
excluded the reaction entirely, rejects a certified index-1 saddle at a *lower* barrier that
connects nothing **[withdrawn 2026-12-28: this saddle does connect]** — the discrimination that cost the all-DFT pipeline 6 GPU h — and DFT then
certifies the survivors. Leave-one-out experiments over the four-reaction family bound the claim
honestly: 2/4 holdouts yield a DFT-certified, IRC-connected TS of the true reaction; 1/4 reproduces
the DFT drive stage's outcome exactly, including its known index-2 limitation; 1/4 (chemistry
outside the training span) fails loudly and is caught by certification. We argue for a division of
labour in which the learned surface performs all exploration and claims nothing, while DFT Hessian
certification — cheap since analytic second derivatives with grid response — remains the sole
arbiter of every shipped number.

## 1. Introduction

Three observations motivate this work.

**Certification is not optional.** In our four-reaction vendor benchmark
(B3LYP-D3(BJ)/def2-TZVP/RI), every published intermediate — accepted, as is common practice, on a
converged force alone — failed its first analytic Hessian: `n_negative` = 1, 2, 2 and 3 rather
than 0. The published mechanisms built on them ("stepwise via pentacoordinate silicate") had to be
retracted in full **[withdrawn 2026-12-31 for rxn 7 and 2027-01-02 for rxn 6: they do go through such an
intermediate]**; the
certified saddles survived unchanged. On 26–33-atom systems with soft
torsions, a force convergence criterion of 0.006–0.01 Ha/Å is satisfied far above the floor of a
shallow valley: measured landings sat 0.8–1.1 eV above floors they reached in 100–231 further FIRE
iterations. Any ML acceleration inherits this lesson: *a claim requires a Hessian, and a pipeline
is only as trustworthy as its acceptance step.*

**Reference zeros are as load-bearing as saddles.** The same audit found the reactant-side
"complex" of two large molecules to be a manifold of near-degenerate van der Waals basins (three
certified basins within 0.044 eV for one reaction), making complex-referenced barriers non-unique
at the 0.05 eV level; one reaction's reference geometry had never been saved at all. We therefore
report barriers against separated reactants — the reference the published reaction *energies*
already used — and archive every geometry a shipped number divides by.

**Foundation potentials are locally excellent and globally untrustworthy in reactive regions** —
and the boundary between those regimes, not average force error, decides whether they are usable
for TS search. Quantifying that boundary, and finding the search algorithm that respects it, is
this paper.

## 2. The certified pipeline (the classical baseline)

Endpoints from mapped SMILES by fragment relaxation and rigid-body placement (binding acceptance
−0.6 < E_bind < +0.05 eV); a restrained drive over the atom-mapped changing bonds (a continuation:
each point relaxes from the previous relaxed point — driving only the forming bonds lets acyclic
systems fake progress by compression, so all changing bonds are driven where needed); Bofill
eigenvector-following refinement; certification by analytic Hessian (`n_negative = 1`; with XC grid
response enabled, 194 s at 26 atoms vs 966 s finite-difference, removing the step-size ambiguity);
IRC connectivity on relaxed landings; and a saddle-side conformer ensemble, since single-conformer
barriers overestimate by 0.20–0.47 eV across this family. Per-reaction cost, all-DFT: ≈6.4 GPU h
for the cleanest reaction (33 atoms), ≈12 h with early-project rework included.

## 3. Foundation surfaces: locally faithful, globally unusable

Because the true force at a certified stationary point is zero, a model's force there *is* its
error — a label-free probe. Three model families, one pattern:

| model | ‖F‖ at certified TSs (Ha/Å) | at minima | global cold-start search |
|---|---|---|---|
| from-scratch equivariant (1k labels) | 0.15+ (underfit) | 0.15+ | — |
| MACE-MP-0 (materials FM) | 0.025–0.052 | ~0.027 | band explodes (fragments fly apart) |
| AIMNet2 (molecular FM, ωB97M) | 0.022–0.079 | 0.010–0.022 | converges to a wrong channel (+10.7 eV phantom, 1.9 Å off) |
| AIMNet2 + Δ (this work) | 0.028–0.072 | — | fails cold **and warm** (below) |

The decisive diagnostic scans a warm band threaded through the *true* holdout TS on the corrected
surface: the reactant→TS half is quantitatively right (…+1.50, +1.55, **+1.27** eV at the TS vs
+1.29 certified) while the TS→product interpolated half crosses a **+14.5 eV phantom wall**.
CI-NEB's climbing image is the highest-energy interior image, so any phantom anywhere on the band
outcompetes the true saddle: warm-starting *through the true TS* still ends 22 Å away. A good
surface can be a bad search space.

## 4. Δ-learning at the target level of theory

Target: `E_B3LYP − E_AIMNet2` over a least-squares atomic-energy baseline (composition-transferable,
unlike per-reaction shifts). Data: 1,010 mined byproduct labels plus 262 new ones — 120 TS-region
samples drawn anisotropically along projected Hessian eigenmodes (amplitude ∝ 1/√|λ|; **zero**
nuclear-overlap rejects in 120, versus 25/1,010 for the isotropic sampling it replaces) and
path/endpoint points. Three reported data-hygiene filters (nuclear overlap < 0.7 Å; failed-method
band geometries; an energy-channel guard for fragment-separated points where NN energies drift
eV-scale while forces stay small) and a residual-learning output scale (init 0.02; without it the
fresh network starts 26× worse than predicting zero). Result: the Δ-model beats the zero-prediction
baseline by ~11% on held-in validation force-RMSE (0.00538 vs 0.00604 Ha/Å) — the honest reading
being that on-distribution average force error of the molecular foundation model is already near
this architecture's floor. What the correction demonstrably buys is *energy shape along channels*:
the holdout barrier estimate improves from +0.99 to +1.20 eV against the certified +1.29, and
seeds land 2× closer (0.149 vs 0.286 Å).

## 5. The fix: continuation search on the learned surface

The production drive is a continuation method — each point relaxes from the previous relaxed point
under a bond restraint — so the walk stays inside the physical valley *by construction* and never
enters the extrapolation regions where phantom walls live. Running the identical protocol
(13 points, K = 8, ring free; inputs: endpoints and the vendor atom map only) on the corrected
surface, on the untouched holdout reaction:

| stage | cost | outcome |
|---|---|---|
| restrained drive (NN) | 20 s, zero DFT | monotone climb; top 0.242 Å from the true TS; all four mapped bonds intermediate |
| Bofill refine (NN, FD Hessians) | 28 s | seed **0.149 Å**; NN barrier +1.20 eV (certified +1.29) |
| DFT accept + certify | 3 gradients + 2 analytic Hessians, 706 s | **2 steps → `n_negative = 1`**, 0.084 Å from the true TS |

**≈33× cheaper (0.2 vs 6.4 GPU h) at the same acceptance standard.** An ablation shows the search
succeeds on raw AIMNet2 too (seed 0.286 Å): the continuation search is the load-bearing fix; the
Δ-correction improves seeds and barrier estimates.

## 6. The conformer-ensemble stage, and what a learned surface cannot do

Single-conformer barriers overestimate by 0.20–0.47 eV across this family, and one reaction's
connecting TS is found *only* by the ensemble stage — so the stage is mandatory, and at 14.9–22.2
GPU-h (measured) it is the pipeline's most expensive. Porting it exposes the sharpest boundary in
this work, because it demands three different things of the surface and gets three different
answers.

**Geometry: excellent.** Refining all five generator samples on the corrected surface lands
0.07–0.36 Å from the DFT landing of the same sample, in 102–186 s with zero DFT. Four of five DFT
refinements started from those landings converge in **one or two steps**.

**Curvature: unusable, and we can say why.** At the DFT tolerance (`neg_tol = 1e-3` Ha/Å²) the NN
calls those landings index 4–12 where DFT says 1 or 2. A finite-difference h-sweep separates cause
from symptom: the Δ-corrected Hessian is **h-dependent by 100×** (−0.540 → −0.005 at a relaxed
minimum across h = 0.005 → 0.05), while raw AIMNet2's is h-stable to four digits. **The Δ-correction
improves gradients and destroys curvature** — it is trained on energies and forces, never on second
derivatives, so finite differences read its gradient roughness. Raw AIMNet2 is smooth but still
carries spurious soft negative modes (−0.0074, −0.0013) at a DFT-certified index-1 point. What
survives on both surfaces is the **dominant** eigenvector, which is exactly what mode-following
needs — and why §5's Bofill refinement works despite all of this.

**Ranking: not at the scale that matters — and half the reason is geometry.** On the held-out
ring-opening reaction the stage orders the five saddles s2 < s0 < s4 while DFT orders them
s0 < s4 < s2: it would have shipped a real TS conformer 0.20 eV too high. A controlled follow-up
separates the cause. Scoring the *same* Δ-model on the DFT-certified conformer geometries gives
Spearman +0.90 and recovers the champion (max pairwise error 0.158 eV); scoring it on the stage's
own NN landings gives +0.70, misses, and doubles the error to 0.313 eV. The stage ranks five
separately relaxed structures, each displaced differently from the saddle it represents, so **half
the ranking error is geometry rather than energy** — and a consistent-geometry re-rank, not a better
energy model, is the indicated fix.

The stage that follows from these three measurements does only what the surface can do — refine
every sample, screen on **connectivity** using the dominant mode (a relaxation, not an eigenvalue
count), drop implausible landings, and hand *every survivor* to DFT for index certification and
ranking:

| holdout | NN work | DFT | outcome | classical | speedup |
|---|---|---|---|---|---|
| rxn 6 (LOO fold) | 304 s | 5 SCF, 1 geometry | screen **rejects s0** — a certified `n_neg = 1` saddle at the *lower* +0.873 eV that connects nothing **[withdrawn 2026-12-28: this saddle does connect]** — and keeps s4: **+0.903 vs classical +0.892 eV** | 22.2 GPU-h | **≈47×** |
| rxn 7 (primary holdout) | 167 s | 24 SCF, 5 geometries | all five connect and certify; the classical champion wins on DFT: **+1.298 vs +1.291 eV** | 14.9 GPU-h | **≈7×** |

Refined to the classical stage's own convergence tolerance, five of six certified landings reproduce
their classical counterpart's barrier to ≤ 0.011 eV and one reproduces it exactly. The sixth
(rxn 7 s3) moves *further* away under tightening — a genuinely different, much softer saddle rather
than an under-converged one, which is the tolerance test discriminating in both directions.

**[withdrawn 2026-12-28: this saddle does connect]** The rxn 6 row is the stage's justification in one line: **barrier ranking picks the wrong saddle
there**, and the classical pipeline spent 6.0 GPU-h on two DFT connectivity verifications to find
that out. The free NN screen reproduced the same discrimination on a fold that had never seen the
reaction. The rxn 7 row is the floor of the method — the saving that remains when the screen rejects
nothing — and it comes from pre-refinement, not from selection: five of six DFT refinements started
from an NN landing converged in one step. End to end, an in-span reaction costs **≈2.3 GPU-h against
≈21.3 GPU-h** all-DFT, ≈9×.

## 7. Transfer boundaries (leave-one-out)

Each fold retrains with the holdout's data fully excluded and runs the holdout's own drive
protocol on the fold surface:

| holdout | seed vs stored champions | DFT verdict | reading |
|---|---|---|---|
| rxn 7 (ring opening) | 0.149 Å | n_neg = 1 in 2 steps — **PASS** | clean transfer, 33× |
| rxn 5 (4-ring opening) | 0.539 Å | n_neg = 1 in 5 steps; **IRC: fwd → product, rev → reactant** | **a new certified connecting TS conformer** (+2.07 eV, the stage's standing single-conformer upper bound) |
| rxn 6 (HCl elimination) | 1.31 Å vs ensemble champion | n_neg = 2, modes −0.172/−0.0014 | **reproduces the DFT drive stage exactly, including its index-2 limitation** — the pathology that motivated the ensemble stage |
| rxn 4 (acyclic) | 1.45 Å; drive top +6.8 eV | n_neg = 3 | **out-of-span failure, caught loudly** by certification (16 solves) |

Scoped claim: transfer succeeds when the holdout's chemistry is spanned by the training reactions,
degrades loudly outside the span, and reproduces the classical pipeline stage-by-stage — including
that stage's known limitations. The certification layer converts every failure mode into a cheap,
explicit rejection rather than a wrong number.

## 8. The surface is a swappable component — and the swap is not uniformly good

Everything above runs on one learned surface (a molecular foundation model plus our Δ-correction).
Repeating the two stages on a *newer, untrained* foundation surface — eSEN, trained on OMol25
(ωB97M-V/def2-TZVPD, 83 elements including Si and Cl, conformers and reactive structures included) —
took one 40-line adapter and no retraining of any kind. The result separates cleanly by stage, and
by whether a quantity is *resolvable* rather than by accuracy.

**Where it wins, decisively.** On the held-out ring-opening reaction the ensemble stage's five
landings sit 0.034–0.046 Å from their DFT counterparts (our trained surface: 0.068–0.401 Å) with
barrier errors ≤ 0.055 eV, and it ranks the champion correctly. DFT then certified **one** geometry
— 1 step, 2 SCF solves, `n_negative = 1`, **+1.292 eV against the classical +1.291** — turning the
ensemble stage from ≈7× into ≈60× (≈39× under a conservative rule that certifies the top two
whenever their gap lies inside the model's error band). End to end the reaction costs 0.46 GPU h
against 21.3 all-DFT, ≈47×.

**Where it does not.** **[withdrawn 2026-12-28: this saddle does connect]** On the elimination reaction the same swap *breaks the connectivity screen*.
The screen exists to reject a certified index-1 saddle that sits at a lower barrier than the true TS
and connects nothing; the new surface passes it and would rank it first. The cause is not accuracy —
its geometries and barriers there are also excellent — but resolvability: that saddle's reaction mode
is −0.0124 Ha/Å² in DFT, and the two surfaces report −0.0045 and −0.0496. **A near-flat mode is
noise on every surface tested**, and a displacement along noise gives an arbitrary verdict. Every
correct screen verdict across both reactions had |λ₁| ≳ 0.05; the single wrong one had 0.0045, which
suggests a resolvability guard — below the band, send connectivity to DFT — but that threshold is
proposed here, not validated.

**Why this is the paper's point rather than a footnote.** **[withdrawn 2026-12-28: this saddle does connect]** This failure is also the one place where
the certification layer does *not* convert an error into a cheap rejection: a DFT Hessian certifies
that saddle happily, because it is a real saddle; only a DFT IRC rejects it. Everywhere else, a
better surface simply made the same protocol cheaper without changing what is claimed. The
contribution that survives a surface swap is the search protocol and the acceptance discipline — and
the speedups reported above should be read as lower bounds that improve as foundation surfaces do.

## 9. Discussion

**Division of labour, now with a measured basis.** The learned surface does everything exploratory —
drives, saddle walks, conformer refinement, connectivity screening — and claims nothing. DFT does
acceptance only: a short refinement, one analytic Hessian, and the ranking. We did not choose this
split on principle; §6 measured it. The surface is trustworthy for positions and for the dominant
eigenvector, untrustworthy for Hessian indices and for energy differences at the 0.1 eV scale, and
those are precisely the two quantities every claim in this field rests on. Every shipped number is
DFT-certified; the NN never has the last word. This is what makes foundation-potential acceleration
compatible with the audit finding of Section 1.

**Errors are made cheap rather than rare.** Each stage's failure mode is caught by the next at a
cost far below the work it saved: the out-of-span drive failure by certification (16 solves); the
wrong ensemble ranking by certifying every survivor (12 solves); a seed that refines to a different
saddle (rxn 7 s3) by the index verdict that would have been needed anyway. The design goal for a
learned surface in a certified pipeline is not accuracy but *recoverability*.

**Why band methods fail here and continuation does not.** Band methods are global: their images are
placed by interpolation into regions no one has validated, and their climbing rule maximises over
the whole band. Continuation is local: its query distribution is anchored to a relaxed physical
path, which is also exactly the region where foundation surfaces are demonstrably good. The match
between *algorithm query distribution* and *surface trust region* — not average accuracy — is the
usable-or-not criterion.

**Costs.** One-time: ≈11.5 GPU h (probes, labels, training, evaluation) + ≈5 GPU h (LOO) + ≈2.6 GPU h
(ensemble stage). Marginal, in-span: ≈0.2 GPU h for the drive stage and ≈2.1 GPU h for the ensemble
stage per reaction, against ≈6.4 and ≈14.9 classical; break-even ≈1 reaction.

**Limitations.** The Δ-correction cannot be used for curvature, and no correction trained on
energies and forces should be expected to be — training on Hessian rows is the obvious remedy and is
untested here. Champion *ranking* stays on DFT, so the ensemble stage's cost scales with the number
of connecting conformers rather than with one. The span criterion is qualitative (ring vs acyclic);
a predictive in/out-of-span signal (e.g. fold-ensemble disagreement) is future work. All results are
gas-phase, closed-shell, one level of theory.

## Data and code availability

All scripts, pre-registered design with dated amendments, certified reference geometries
(`docs/results/data/*_certified.npz`), and per-run logs are in the project repository; every table
row above names its source result document.
