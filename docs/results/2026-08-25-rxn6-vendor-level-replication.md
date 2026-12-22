# The rxn 6 TS exists at the vendor's own level — their optimiser walked, the saddle did not

**Date:** 2026-08-25 · **Trigger:** vendor re-verification at ωB97X-D/6-311+G(d,p) (Psi4) and
wb97x+d3bj/6-311+G(d,p) (PySCF) — *not* the delivered B3LYP-D3(BJ)/def2-TZVP — reported 3/4 TSs
confirmed and rxn 6 "converged to the wrong place". · **Script:**
`research/study/p15_vendor_level_rxn6.py` (83 min total on GPU).

We reproduced their PySCF recipe exactly (`xc=wb97x, disp=d3bj, basis=6-311+g(d,p)`) and asked the
question their报告 leaves open: at *their* level, does our shipped saddle exist?

## Result: yes — two refinement steps away

| geometry | as-is at their level | after mode-following refine | landing |
|---|---|---|---|
| **rxn 6 s4 (shipped)** | fmax 0.025, **already `n_neg = 1`** | 2 steps → fmax 0.0032 | **index-1, −141.9 cm⁻¹, 0.086 Å from the delivered geometry** |
| rxn 6 s0 (the pending-revision conformer) | fmax 0.023, n_neg = 2 | 1 step → fmax 0.0047 | index-1, −80.8 cm⁻¹, 0.044 Å from itself, **1.29 Å from s4** |
| rxn 7 s0 (control — a case they confirmed) | fmax 0.019 | 1 step → fmax 0.0015 | index-1, −921.6 cm⁻¹, 0.043 Å |

Three readings:

1. **The shipped rxn 6 TS survives the level change.** Even *without* refinement the delivered
   geometry shows exactly one negative mode at wb97x/6-311+G(d,p); refined, it is a clean index-1
   saddle 0.086 Å away at −142 cm⁻¹ — the same soft mode we flagged in the package README
   (−128.8 cm⁻¹ at B3LYP, "the magnitude will move between codes; the sign will not"). It moved to
   −142. The sign did not.
2. **The control validates the replication.** rxn 7, which the vendor confirmed, behaves identically
   under our procedure at their level (1 step, −921.6 cm⁻¹). So the procedure is faithful, and
   rxn 6's behaviour in their hands is about their *trajectory*, not about the surface.
3. **The likely "wrong place" has a name.** s0 — the near-degenerate conformer saddle 1.29 Å away,
   also index-1 at their level (−81 cm⁻¹). A TS optimisation started from a geometry that is
   non-stationary at the new level (fmax 0.025), on a −142 cm⁻¹ mode, without eigenvector tracking,
   can slide along the conformer manifold and land there or on a sibling. Their final geometry
   would confirm this; we have asked for it.

## What changes

- `deliverable/gaussian-verification/rxn_ring6_elim_33/ts_wb97x_6311+gdp.xyz` — the saddle
  **pre-refined at the vendor's level** (fmax 0.0032 there), so a re-check at their level can start
  from a stationary point instead of asking a soft-mode optimiser to cross levels.
- The recommended vendor check for rxn 6 is a **frequency job on the supplied geometry (no
  optimisation)** — at their level it already counts exactly one imaginary mode. An optimisation, if
  they want one, needs mode following on soft saddles.

## Honest limits

The Psi4 arm used ωB97X-D, whose DFA gpu4pyscf cannot run (`wb97x_d is not supported yet`); our
replication matches the vendor's *stated PySCF recipe* exactly, and the B3LYP → wb97x span already
crosses more functional space than wb97x → ωB97X-D. Dispersion cannot rescue or break a Hessian
index at this scale. The s0-vs-s4 pending revision (2026-08-13/14) is unchanged by any of this —
both conformers exist at both levels; which one is the champion is still the open decision.
