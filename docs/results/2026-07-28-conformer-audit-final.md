# Conformer-ensemble audit — final barriers for all four vendor reactions

**Date:** 2026-07-28 · Follows `2026-07-26-rxn4-barrier-correction-and-rits-eval.md`. Method: refine
all five RitS samples per reaction; champions verified by h-sweep (3 step sizes) + IRC connectivity;
revisions only for champions that CONNECT the reaction.

> **Reaction 7, 2026-12-31:** where this document says that reaction 7 is concerted, it is out of date. It
> goes in two steps, through a certified five-coordinate intermediate, with the same s0 on top
> (`2026-12-31-rxn4-goes-in-two-steps.md`).
>
> **Reaction 6, 2027-01-02:** the same holds for reaction 6, except that its highest point is neither s4
> nor s0 but the first of two new transition states (`2027-01-02-rxn3-goes-in-two-steps.md`).

## Final numbers

| reaction | published | **final** | basis |
|---|---|---|---|
| rxn 4 (acyclic, 26) | +2.015 | **+1.545 eV** | ensemble champion, fully certified (2026-07-26) |
| rxn 5 (4-ring, 27) | +1.208 | **+1.005 eV** | s2: h-stable n_neg=1 (mode −0.124), IRC fwd→product / rev→"reactant-side intermediate" at +0.762 — **that landing is uncertified** and the analogous species at +1.065 is `n_neg = 2` (2026-07-31); the barrier stands, the stepwise reading does not |
| rxn 6 (6-ring+HCl, 33) | +1.331 | ~~+1.331 stands~~ → **+0.892 eV** (2026-07-31) | s4 after all: the rejection below was an artefact — see the correction |
| rxn 7 (6-ring open, 33) | +1.617 | **+1.291 eV** | s0: h-stable n_neg=1 (mode −0.193), IRC fwd→"intermediate" / rev→product — **that intermediate is `n_neg = 2`** and its energy is +0.777, not +0.948 (2026-07-31); barrier stands, mechanism does not |

Single-conformer overestimation across the family: **0.20–0.47 eV** (rxns 4/5/7), and **0.44 eV for
rxn 6** once its rejection was overturned — it was never the outlier this document took it for. The
audit's cost: ~2.5 GPU-days total; the corrections are rate-relevant at any process temperature.

## Correction (2026-07-31): the rxn 6 rejection was an artefact, s4 is the TS

Full account in `2026-07-31-uncertified-intermediates-four-mechanisms-retracted.md`. In short,
the section below is wrong in three places and the reasons are worth keeping:

1. **s4's reverse landing was not a minimum.** Analytic Hessian at two independently obtained
   geometries gives `n_negative = 1` (+0.846 and +0.830 eV); a free relaxation at `fmax_tol=0.0015`
   slides it 3.591 Å and releases 1.012 eV, breaking O–Si 1.950 → 3.367 onto the reactant side. The
   "O–Si-associated intermediate at +0.846" is a shoulder, not a species.
2. **The rejection turned on 0.01 Å.** `champions.py:57` requires `f2 > 2.0 or f1 > 2.5`; s4's
   landing gave `f2 = 1.99`. rxn 5 s2 (2.11) and rxn 7 s0 (2.15) cleared the same threshold by
   0.11–0.15 Å. Relaxed properly, s4's landing is `f2 = 2.454, f1 = 3.367` — **it CONNECTS under this
   document's own unmodified criterion.**
3. **The cheap linkage check was never the obstacle.** Two restrained drives — outward from the
   adduct and inward from the contact pair — are monotone and continuous at `fmax ≈ 0.006`, meeting
   in the middle: there is no association barrier and no pentacoordinate well on this surface at all.

**Revised: +0.892 eV, concerted four-centre metathesis, n_neg=1 h-stable, forward IRC → product,
reverse → reactant side.** The reactant-side zero is itself uncertain by ≤0.18 eV (two deeper
complexes found, neither yet `n_neg = 0` certified); that shifts the absolute value, not the 0.44 eV
revision, since both ends move together.

**Standing rule this cost us:** the audit certified saddles (`n_neg = 1`) but accepted *intermediates*
on a converged force alone. `fmax < 0.006` is satisfied far above the floor of a soft valley on a
27–33-atom system. A minimum claim now requires `n_negative = 0`.

Applying that rule to the rest of the set, **four of four tested are not species**:

| intermediate | `n_negative` | free relaxation at `fmax_tol = 0.0015` |
|---|---|---|
| rxn 6, O–Si adduct (+0.846) | **1** | 3.591 Å, −1.012 eV → reactant side |
| rxn 5, pentacoordinate Si (+1.065) | **2** | 5.375 Å, −1.144 eV → **the reactant complex** |
| rxn 7, pentacoordinate Si (+0.777, published +0.948) | **2** | 3.324 Å, −0.841 eV → reactant side |
| rxn 4, contact pair (+0.405) | **3** | 2.189 Å, −0.522 eV → reactant side, **below its own zero** |

So reactions 5 and 7 are concerted as well, and the "IRC → intermediate" landings in the table above
describe under-relaxed points on a slope rather than species. **The barriers in the table survive —
they were certified saddles throughout. The mechanisms do not.**

One further exposure this audit did not check: **the zero of every barrier is uncertified too**, and
all three stored zeros have now been tested. Reaction 5's is a minimum (`n_neg = 0`); **reaction 6's
and reaction 7's are saddles** (`n_neg = 1`), relaxing 0.192 and 0.212 eV lower; reaction 4's
geometry was never saved and cannot be tested at all. A zero that is too high *understates* its
barrier, so this compounds rather than cancels: **the four numbers above are lower bounds by
0.04–0.23 eV.**

The deeper problem is that a complex-referenced barrier is not uniquely defined here. Reaction 6's
reactant side holds three **certified** basins within 0.044 eV, differing only in how the two
fragments sit against each other — the "reactant complex" of two large molecules is a floppy van der
Waals manifold, and which basin the endpoint construction landed in was luck. Referenced to each
reaction's deepest certified basin, the barriers are **+1.716 (rxn 4), +1.084 (rxn 5), +1.117 (rxn 6),
+1.503 eV (rxn 7)**. **Barriers against separated reactants** — **+1.405 (rxn 4), +0.789 (rxn 5),
+0.735 (rxn 6), +1.229 eV (rxn 7)**, lowest certified monomer conformers — depend on no basin at all,
are the conventional reference for a gas-phase bimolecular rate, and match the reference the published
reaction *energies* already use. The two differ by each reaction's certified basin binding energy
(0.27–0.38 eV; note this is the basin binding energy, NOT the energy-diagram error, which is the smaller 0.08–0.23 eV binding energy of the complexes the report actually used). Full account and both references:
`2026-07-31-uncertified-intermediates-four-mechanisms-retracted.md`; computation in
`.scratch/zero_close.py`, reference geometries persisted to `docs/results/data/*_certified.npz`.

## rxn 6: why it stands, and the open indication *(superseded — see the correction above)*

Both audit champions had reaction modes an order of magnitude softer than the published channel's
(−0.012/−0.045 vs −0.126) — pre-registered as suspicious before IRC ran. IRC confirmed:
- s0 (+0.873): both directions land reactant-side. A conformer-rearrangement saddle. **Rejected.**
- s4 (+0.892): *forward genuinely reaches the product* (HCl formed, Si–Cl broken); reverse lands an
  O–Si-associated intermediate at +0.846. **If** that intermediate connects to the reactant complex
  below ~+0.9, the true barrier is ≈ +0.892, not +1.331. The cheap linkage check failed its safety
  gate (linear path min pair distance 0.12 Å), so this is **unresolved**: resolving it needs a real
  path method (curved interpolation / NEB) between two 33-atom conformer basins.

Honest status: **+1.331 eV, audited, with a documented indication of a possibly ≈0.4 eV lower
channel.** For the vendor: rxn 6's number is an upper bound with the caveat attached; the other
three are ensemble-audited values.

## Prediction ledger (audit round)

Pre-registered "rxn 6 champions will fail IRC": s0 exactly as predicted; s4 half — it failed the
strict criterion (reverse side not the reactant complex) while genuinely reaching the product
forward. Recorded as 1.5/2.

## Standing rule (added to the pipeline)

**A barrier claim now requires a saddle-side conformer ensemble**, not one refined saddle: generate
(RitS or equivalent) → refine all samples → certify each (n_neg=1, h-sweep) → IRC the champion →
report the lowest CONNECTING saddle. Single-conformer numbers are upper bounds and must be labeled
as such.
