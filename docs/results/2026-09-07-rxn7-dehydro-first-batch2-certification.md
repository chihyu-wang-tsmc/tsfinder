# rxn7_dehydro_54 certified — the first batch-2 reaction, and what it took

**Date:** 2026-09-07 · **Level:** wb97x+D3(BJ)/6-311+G(d,p) (the acceptance standard) ·
**Route:** stage 0 auto-built endpoints → forming-only drive → RitS ensemble (5) → screen →
DFT certification + spectator-rotor settling · **Scripts:** the tsfind pipeline plus
`research/study/p17_rxn7d_mode2.py`, `p17b_rotor.py`.

## Result

| | |
|---|---|
| `n_negative` | **1** (analytic; reaction mode −0.5224 Ha/Å², imag **−1452.4 cm⁻¹**) |
| IRC | **connects** — fwd → reactant side; rev → product side (N–O 1.41, H–H 0.76 formed) |
| **barrier vs separated reactants** | **+5.99 eV** |
| barrier vs reactant complex | +6.24 eV |
| reaction energy (separated) | +2.36 eV endothermic → reverse barrier ≈ +3.6 eV |
| geometry | `docs/results/data/rxn7_dehydro_54_ts_certified.npz` |

**Chemical reading for the vendor:** the uncatalysed thermal path is quantitatively infeasible —
+2.4 eV of endothermicity with another ~3.6 eV of intrinsic barrier on top. This is why
dehydrocouplings of this type are run catalytically; the number makes that argument exact.

**One honest caveat.** The settled spectator rotor sits at force constant −0.0007 Ha/Å² — below our
−1e-3 counting threshold (hence `n_negative = 1`) but, mass-weighted, a **−47i cm⁻¹** hair that a
frequency printout in another code will show as a second imaginary. Its eigenvector is 99.7 % on
the spectator NEt group (measured), so it is a rotor at a nearly-flat torsion, not a reaction
coordinate; one more hop-and-refine cycle would likely turn it positive and is queued behind the
rxn5/6 runs for whenever this geometry becomes vendor-facing.

## What this reaction bought the pipeline (all fixed, tested, pushed)

1. **The auto drive policy mis-drove it** — all-four-bond linear driving tears a dehydrocoupling
   apart (breaking bonds dragged to their fully-broken targets). The free four-centre diagnostic
   caught it at zero DFT cost; forming-only drive produced a genuine four-centre top. STAGES.md
   rule confirmed: check the diagnostic, override the policy.
2. **The fixed 3 eV plausibility cap was wrong for endothermic chemistry** — it discarded every
   plausible candidate (6.3–6.8 eV) while soft sub-asymptote junk sailed through. Replaced by a
   physical window: floor = ΔE − 1.5 (no TS below the product asymptote — physics), ceiling =
   ΔE + 4.5 (a junk guard sized to the largest credible reverse barrier).
3. **The spectator-rotor pathology recurred at 54 atoms** exactly as batch 1's rules predicted:
   ±0.25 Å Newton-style displacement slid back (mode −0.0028 → −0.0019); reading the eigenvector
   first (0.3 % on reacting atoms) and hopping 0.9 Å over the rotor ridge settled it in two cycles
   (−0.0019 → −0.0010 → −0.0007, barrier relaxing 6.28 → 6.12 → 6.24 across rotamers).

Also new since batch 1: A+B→C endpoint topologies (rxn6_cage's product is one molecule), and all
long-running jobs point TMPDIR at home scratch after a full /tmp tmpfs killed one mid-Hessian.
