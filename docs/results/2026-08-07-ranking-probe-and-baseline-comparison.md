# The ranking failure is half geometry — and GFN2-xTB is a better baseline than AIMNet2 here

**Date:** 2026-08-07 · **Cost:** 55 s, zero DFT · **Scripts:** `.scratch/study/p10_rank_probe.py`,
`p10b_landing_vs_certified.py` · **Corrects:** a claim in
`2026-08-06-nn-conformer-ensemble-stage.md`.

The ensemble stage's one remaining DFT dependence is *ranking*: because the NN could not order the
conformers, DFT had to certify every screened survivor, which is why rxn 7's stage speedup is ≈7×
rather than ≈30×. This probe asks whether that is really an energy-model limitation. It is a pure
ranking test on geometries whose DFT answer is already certified, so it costs nothing.

## Correction: the Δ-model *can* rank; the stage was ranking the wrong things

The 2026-08-06 document concluded "the NN cannot rank conformers." On the DFT-certified conformer
geometries that is **not** what the same model does:

| what was ranked | NN order | DFT order | Spearman | champion | max pairwise error |
|---|---|---|---|---|---|
| **DFT-certified geometries** | s0, s3, s2, s4, s1 | s0, s3, s4, s2, s1 | **+0.90** | **HIT** | 0.158 eV |
| **the stage's own NN landings** | s2, s0, s4, s1, s3 | s0, s4, s2, s1, s3 | +0.70 | MISS | 0.313 eV |

Both rows are the same Δ-model and the same five conformers; the second scores the NN landings
against the DFT energies *of those landings* (P9b), so it is a fair comparison. **Geometry accounts
for 0.155 eV — half the total ranking error.** Ranking five separately relaxed NN landings compares
five structures that are each displaced differently from the saddle they represent; ranking the same
conformers at consistent geometries recovers the champion.

The practical consequence is a cheap experiment, not a new model: re-rank the screened survivors at a
consistent geometry (a fixed short relaxation, or single points on a common protocol) before deciding
what DFT certifies. If that reproduces the certified-geometry row, the stage certifies **one**
geometry instead of five and rxn 7 moves from ≈7× toward ≈30×.

## Both GFN2-xTB and OMol25's eSEN beat our incumbent surface — eSEN by a wide margin

| surface | ‖F‖ at rxn 7's five certified saddles (Ha/Å, true value 0) | rxn 7 conformer order | max pairwise error |
|---|---|---|---|
| raw AIMNet2 | 0.036–0.053 | Spearman +0.40, champion MISS | 0.269 eV |
| AIMNet2 + Δ (incumbent) | 0.037–0.054 | Spearman +0.90, champion HIT | 0.158 eV |
| GFN2-xTB | 0.013–0.019 | Spearman +1.00, champion HIT | 0.139 eV |
| eSEN-sm-conserving (OMol25) | **0.0067–0.0129** | Spearman +0.90, champion HIT | 0.049 eV |
| **uma-s-1p1 (OMol25)** | 0.0079–0.0157 | **Spearman +1.00, champion HIT** | **0.031 eV** |

All measured on the label-free probe: at a certified stationary point the true force is zero, so the
model's force *is* its error. **eSEN is ≈5× more accurate than our incumbent surface at the exact
points that matter, and its ranking error is 3× smaller than anything else tested — with no training
on our data and no Δ-correction at all.** Its only rxn 7 ordering mistake swaps s2 and s4, a pair
DFT separates by **0.007 eV**; the champion and every consequential gap are right. On rxn 6 it
reproduces the DFT order exactly (ρ = +1.00, error 0.089 eV).

This is the first surface tested whose relative-energy error (0.049 eV) is smaller than the
conformer gaps that decide a champion (0.04–0.2 eV) — i.e. the first one that could let the ensemble
stage certify **one** geometry instead of five.

One caveat that does not affect ranking: eSEN/OMol25 is ωB97M-V/def2-TZVPD while our target is
B3LYP-D3(BJ)/def2-TZVP, so a Δ-correction is still required for target-level *absolute* barriers.
Ranking conformers of one reaction is insensitive to that offset, which is exactly why this probe is
informative before any retraining.

**UMA orders rxn 7 perfectly** (ρ = +1.00, max pairwise error **0.031 eV**) — the best ranking of
anything tested, and it reproduces rxn 6's order exactly too (error 0.073 eV). eSEN has slightly
better forces; UMA has better energies. Both are in a different league from the incumbent, and the
pipeline was run on eSEN (`2026-08-07-omol25-surface-swap.md`).

**GFN2-xTB is worth keeping in view despite finishing second**, for three reasons that the ranking
table does not capture: it is physics-based, so it extrapolates gracefully
where a neural surface hallucinates (our +14.5 eV phantom walls and the out-of-span rxn 4 failure are
both extrapolation pathologies); it covers Si and Cl natively; and it is the baseline that
DeePEST-OS (*Nat. Commun.* 2026, [10.1038/s41467-026-72945-0](https://doi.org/10.1038/s41467-026-72945-0))
builds its Δ-model on, reporting TS geometry RMSD 0.12 Å and **barrier MAE 0.60 kcal/mol
(0.026 eV)** — an order of magnitude better than our 0.14–0.31 eV, from 74,837 training reactions
against our ~1,300 points. That paper's element coverage is C, H, O, N, S, P, F, Cl, Br, I —
**no silicon** — so the recipe transfers to us but the model does not.

## One metric in the table above is misleading, and the reason is the stage's whole point

rxn 6 scores "champion MISS" for both AIMNet2 variants. That is not a surface failure: **DFT itself
puts the conformer saddle s0 (+0.873) below the true TS s4 (+0.892)**, so *no* energy ranking can
select s4. Only connectivity can — which is exactly what the screen is for, and exactly why the
screen and the ranking are separate stages. (GFN2-xTB's "HIT" there comes from an ordering error
that happens to help, not from insight: its Spearman on rxn 6 is +0.50.)

## What this changes

1. The paper's §6 claim must be narrowed from "the NN cannot rank conformers" to **"ranking
   separately-relaxed NN landings loses the champion; half of that error is geometry, and the energy
   model ranks consistent geometries correctly."**
2. The next experiment is the consistent-geometry re-rank — hours, not a training run.
3. **The baseline should be swapped, and the measurement now says to what.** eSEN (OMol25) is 5×
   better on forces at our certified saddles and 3× better on ranking than our incumbent
   AIMNet2 + Δ — untrained on our data. The whole Δ-learning apparatus was built to close a gap that
   a better foundation model closes for free; the honest reading is that our contribution is the
   *search protocol and the certification discipline*, not the surface, and the surface is a
   swappable, improving component. Re-running the drive and ensemble stages on eSEN is the
   highest-value next run.
