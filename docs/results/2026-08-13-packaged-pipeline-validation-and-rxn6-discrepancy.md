# The packaged pipeline on all four reactions — 4/4 certified, and one verdict that disagrees with the record

**Date:** 2026-08-13 · **Tool:** `tsfind` (`tsfind run <reaction>`, three processes, bundled
endpoints) · **Search surface:** eSEN-sm-conserving (OMol25), untrained on this project's data ·
**Reference:** B3LYP-D3(BJ)/def2-TZVP/RI.

The packaged pipeline was run end to end on all four vendor reactions to check that it reproduces
the hand-run study results. Three do. The fourth reproduces the *geometry* and reverses the
*connectivity verdict*, and that disagreement is the substantive content of this document.

## Result

| reaction | champion | `n_negative` | reaction mode | barrier vs complex | study value | agreement |
|---|---|---|---|---|---|---|
| rxn 7 (6-ring opening) | s0 | 1 | −0.2183 | **+1.292 eV** | +1.291 | **0.001 eV** |
| rxn 5 (4-ring opening) | s2 | 1 | −0.1246 | **+1.001 eV** | +1.005 | **0.004 eV** |
| rxn 4 (acyclic) | s0 | 1 | −0.3250 | **+1.572 eV** | +1.545 | 0.027 eV — see note |
| rxn 6 (6-ring + HCl) | **s0** | 1 | −0.0116 | **+0.857 eV** | +0.892 (s4) | **verdict differs** |

*rxn 4 note:* its bundled endpoints are the SMILES-**rebuilt** ones (the original reference geometry
was never saved — the audit's oldest gap), so its complex-referenced barrier divides by a different,
reproducible zero. The 0.027 eV offset is a change of reference, not a disagreement about the saddle.

Also worth recording: **rxn 4's drive stage is the one that fails out-of-span**, and the ensemble
route certified it anyway. A generator that consumes only connectivity does not inherit the search
surface's training span.

## The rxn 6 discrepancy

The 2026-07-28 conformer audit certified rxn 6's s0 as an index-1 saddle at +0.873 eV and then
**rejected it on connectivity** — "both directions land reactant-side. A conformer-rearrangement
saddle." The published rxn 6 barrier (+0.892 eV) is s4, the next candidate up.

The packaged pipeline lands on the same stationary point and reaches the opposite verdict:

| | study (`champions.py`, 2026-07-28) | `tsfind` (2026-08-13) |
|---|---|---|
| geometry | — | **0.046 Å** from the study's s0 |
| mode | −0.01242 | −0.0116 |
| barrier | +0.873 | +0.857 |
| IRC forward | `[1.02, 2.59, 1.81, 1.88]` — partially formed | `[2.06, 4.02, 1.63, 1.29]` — **product side** |
| IRC reverse | `[0.98, 2.23, 1.98, 2.21]` — reactant side | `[0.97, 2.23, 2.02, 2.27]` — reactant side |
| verdict | conformer saddle, rejected | **CONNECTS** |

**The geometries agree; the forward landing does not.** The study relaxed its IRC landings to
`fmax_tol = 0.01` with 400 iterations; `tsfind` relaxes to 0.006 with 500, and both of its landings
converged. The study's forward landing has both forming bonds at 1.81 and 1.88 Å — stretched but
not made, i.e. **stopped on a slope**. The tighter relaxation carries it the rest of the way to
1.63 and 1.29 Å, which is the product.

This is not a new failure mode. It is **the same one the audit already found and corrected once**:
on 2026-07-31 the rxn 6 s4 rejection was overturned for exactly this reason — its landing had
stopped at `f2 = 1.99` against a 2.0 threshold, and "relaxed properly" it read 2.454. The standing
rule that came out of that ("connectivity must be evaluated on relaxed geometries; a threshold
applied to an unconverged landing is a coin flip") applies here too, and s0 was never re-examined
under it.

### What follows if this holds

s0 connects **and** sits 0.035 eV below s4, so it — not s4 — is rxn 6's ensemble champion, and the
reaction's barrier revises from **+0.892 to +0.857 eV** against the complex (and correspondingly
from +0.735 to ≈+0.700 eV against separated reactants).

### Adjudication (2026-08-14): the eigenvector settles it

The cheapest discriminating question is not where a relaxation lands but **what the reaction mode
moves**. At a genuine four-centre transition state the single negative mode lengthens both breaking
bonds and shortens both forming bonds. At a conformer-rearrangement saddle it moves spectator groups
and leaves the reacting bonds alone. That is a property of the eigenvector — no relaxation, one
analytic Hessian per geometry (`.scratch/study/p12_rxn6_adjudicate.py`, 645 s for both):

| d(bond)/d(step) along the reaction mode | **s0 (disputed)** | **s4 (published champion)** |
|---|---|---|
| O5–H27 (breaking) | **+0.037** | **+0.142** |
| Si6–Cl17 (breaking) | **+0.349** | **+0.700** |
| O5–Si6 (forming) | **−0.169** | **−0.200** |
| Cl17–H27 (forming) | **−0.329** | **−0.385** |
| total motion on the mapped bonds | 0.883 Å/step | 1.428 Å/step |
| fraction of the mode on the 4 reacting atoms | **47.2 %** | **63.4 %** |
| mode | −0.01159 | −0.04525 |

*(uniform distribution over 33 atoms would put 12.1 % on four atoms)*

**Both signs match on all four bonds, and both concentrate ~4–5× the uniform share of their motion on
the reacting atoms.** s0's mode is weaker and flatter than s4's, but it is qualitatively the same
four-centre reaction coordinate — not a spectator mode. The 2026-07-28 label "conformer-rearrangement
saddle" does not survive this.

So two independent lines now agree that s0 connects: the relaxed IRC landing reaches the product
side, and the eigenvector has the four-centre signature.

**What was not run, and why.** The planned `fmax_tol = 0.0015` re-relaxation was judged redundant
rather than skipped for cost: the forward landing already has O5–Si6 at 1.63 Å and Cl17–H27 at
1.29 Å — full bonds (free HCl is 1.27 Å) — so it is over the ridge, and relaxing further can only
deepen into the product basin, not reverse the side. Certifying that landing as a minimum
(`n_negative == 0`) remains worth doing if anyone wants to *name the product species*, but it is not
what the connectivity verdict rests on.

### Consequence, and what still gates it

s0 connects and sits 0.035 eV below s4, so on the evidence above it — not s4 — is reaction 6's
ensemble champion, and the barrier moves from **+0.892 to +0.857 eV** against the complex
(≈+0.735 → +0.700 eV against separated reactants).

**This is a recommendation to revise, not a revision.** It changes a number already delivered to the
vendor, and the standing practice in this project is that such a change is announced, not applied
quietly. It is listed with the other vendor-facing decisions in `../GUIDE.md`.

## Reading

The packaged pipeline reproduces the study to 0.001-0.004 eV where the study's own verdict was
sound, and the one place it disagrees is a case the audit had already shown to be fragile in exactly
that way — found not by better chemistry but by a stricter default relaxation applied uniformly. The
tooling did what tooling is for: it applied the standing rule everywhere, including where the
hand-run analysis had not gone back to.
