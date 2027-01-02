# rxn3's transition state is s0, not s4: the 08-31 verdict stopped on a slope

**Date:** 2026-12-28 · **Reaction:** `rxn3_ring6_elim_33` ("rxn 6" to the vendor and in every
document before 2026-09-04) · **Level:** wb97x + D3(BJ) / 6-311+G(d,p), unchanged ·
**Tolerance:** fmax < 0.0005 Ha/Å, ten times tighter than on 2026-08-31 · **Script:**
`refine_rxn3.py` in <https://github.com/chihyu-wang-tsmc/tsfinder-gpu-tasks-rxn3> (one 80 GB A100,
3 h) · **Replaces:** the rxn 6 section of `2026-08-31-recertification-at-vendor-level.md`

> **Update, 2027-01-02: there is a lower way, by 0.047 eV.** It goes in two steps, through a
> five-coordinate intermediate, and its highest point lies at −0.140 eV against separated reactants and
> +0.621 eV against the complex (`2027-01-02-rxn3-goes-in-two-steps.md`). What this document says about s0
> and s4 stands: s0 connects the reactants to the product, in one step, and it lies 0.361 eV below s4.
> "The champion" and "the barrier" below are those of 2026-12-28.

## Result

| | **s0** | s4 |
|---|---|---|
| energy (Ha) | −4233.357052 | −4233.343789 |
| fmax (Ha/Å) | 0.00006 | 0.00034 |
| negative modes, no counting threshold | 1 | 1 |
| lowest frequencies (cm⁻¹) | −63, 37, 47, 55 | −109, 31, 41, 52 |
| relaxed landing, forward | product, 0.728 eV below | product, 0.698 eV below |
| relaxed landing, reverse | reactant, 0.498 eV below | reactant, 0.965 eV below |
| **barrier vs reactant complex** | **+0.668 eV** | +1.029 eV |
| **barrier vs separated reactants** | **−0.092 eV** | +0.269 eV |

**The champion is s0. It connects reactant to product, and it lies 0.361 eV below s4.** s4 is a real
transition state of the same reaction as well, only a higher one.

Both zeros were relaxed to the same tolerance: the complex to −4233.381596 Ha, the two separated
molecules to −485.175613 and −3748.178048 Ha. The negative number against separated reactants is not
an error. The two molecules bind by 0.760 eV before they react, and the top of the pass lies below
the point where they started. The climb that has to be made is the one out of the complex, 0.668 eV.
All of these are potential energies, with no zero-point, thermal or counterpoise correction.

The four changing bonds, in Å:

| | O5–H27 | Si6–Cl17 | O5–Si6 | Cl17–H27 |
|---|---|---|---|---|
| s0 | 0.965 | 2.190 | 2.018 | 2.259 |
| s4 | 1.005 | 2.521 | 1.803 | 1.904 |

At s0 the oxygen is already close to the silicon (2.018 Å, against 1.64 Å in the product), and the
proton has not moved yet (0.965 Å, against 0.961 Å in the complex). Proton transfer and the departure
of HCl come after the top, and they are downhill: three DFT energies on the way to the product, with
O5–H27 at 1.00, 1.08 and 1.22 Å, lie 0.201, 0.291 and 0.474 eV below s0. The path itself was followed
on a learned surface (UMA); only the three energies are DFT. No second pass was found on this way.

## What went wrong on 2026-08-31

**The landings were read before they had landed.** The connectivity check displaces the saddle along
its reaction mode and relaxes both sides. On 08-31 it stopped at fmax 0.006 Ha/Å, and s0's two sides
read (O5–H27, Si6–Cl17, O5–Si6, Cl17–H27, in Å):

| | 08-31, fmax 0.006 | 12-27, fmax 0.002 |
|---|---|---|
| side A | 0.967, 2.224, 1.977, 2.293: "reactant side" | 0.959, 2.064, 2.936, 3.054: **reactant**, 116 steps, 0.713 eV below |
| side B | 0.993, 2.547, 1.815, 1.953: "reactant side" | 1.784, 3.632, 1.644, 1.303: **product**, 136 steps, 0.935 eV below |

Side B of 08-31 has O5–Si6 at 1.815 Å and Cl17–H27 at 1.953 Å. That is neither reactant nor product.
It is a point on the way down to the product. Side A stalled as well, with all four bonds within
0.05 Å of the transition state that the tighter refinement found later.

This project has now made the same mistake with the same saddle twice. The first B3LYP check
(2026-07-28) stopped at 1.02, 2.59, 1.81, 1.88 Å and called s0 a conformer saddle; the tighter one on
2026-08-13 carried it to the product. The 08-31 document read the B3LYP and ωB97X verdicts as a
dependence on the functional. **That reading is withdrawn. s0 connects at both levels.**

**The saddles were not at the top yet.** fmax 0.005 Ha/Å is enough where a molecule is stiff. Here the
softest directions have curvatures of 0.0002 to 0.003 Ha/Å², and s0 passed the test at 0.0020 while
0.001 to 0.002 Ha/Å remained in each of them. It also had two weak negative modes (−22 and −17 cm⁻¹),
too weak for the counting threshold of 0.001 Ha/Å². Relaxed to the end:

| | falls by |
|---|---|
| s0 | 0.358 eV |
| s4 | 0.082 eV |
| reactant complex | 0.109 eV |
| separated reactants | 0.011 eV |

The old gap between s0 and s4 (0.071 eV) was smaller than what either still had to fall, so only the
refinement settled their order.

**The refined s0 is a different conformer from the old one.** It moved by 1.45 Å (RMSD): the
six-membered ring puckers differently, with ring torsions up to 51° apart, and the silanol sits on it at
another angle. It keeps the name s0 because it was reached from s0, but it now lies 1.3 Å or more from
all five generated guesses. For that reason its file is called `rxn6_ts_refined_s0.xyz` and not
`rxn6_ts_s0.xyz`: a file `_ts_s<k>` is taken to be the structure nearest to guess k.

## How it was computed

1. **Re-check, 12-27, one RTX 3060 (6 GB).** s0 was refined again with DFT from its candidate and
   gave the 08-31 saddle again (−77 cm⁻¹ and 0.084 eV below s4; 08-31 had −81 and 0.071). Both
   landings were relaxed to 0.002 Ha/Å.
2. **Refinement, 12-28, one A100 (80 GB): 97, 69 and 18 minutes** for s0, s4 and the reactant
   complex. Uphill along the reaction mode, downhill along all others, until fmax < 0.0005 Ha/Å and
   the quadratic model expects less than 0.5 meV more. Then an analytic Hessian in which every
   negative mode counts, both landings, and the count repeated on a denser grid (s0 −65, 33, 43, 53;
   s4 −115, 31, 33, 48 cm⁻¹).
3. **Coordinates, 12-28 and 12-29, CPU.** The files of step 2 could not be copied off that machine, so
   s0 and the reactant complex were relaxed again here with the same DFT. s0 agrees to 0.05 meV and to
   0.002 Å in the four bonds, with fmax 0.00041 Ha/Å. The complex agrees to 0.03 meV and, being much
   softer, to 0.005 Å, with fmax 0.00022. The separated reactants were relaxed here too. s4 was not: its
   starting structure and the script are in the repository named at the top.

Archived in `data/`: `rxn3_ring6_elim_33_ts_s0_refined.npz`,
`rxn3_ring6_elim_33_reactant_complex_refined.npz` and
`rxn3_ring6_elim_33_monomer_{silanol,ring6}_refined.npz`. The copy for the vendor is
`deliverable/vendor-level-wb97x/rxn6_ts_refined_s0.xyz`.

## What this does not settle

- *Settled on 2026-12-30:* **the archived coordinates have a Hessian of their own.** On the archived
  files, s0 has one negative mode (−63, 37, 47, 55 cm⁻¹) and the reactant complex has none
  (`2026-12-30-four-champions-at-one-tolerance.md`). The landings were computed on the A100's own
  structures, which agree with the archived ones as stated in step 3.
- *Settled on 2027-01-02, by a wider search:* **there is a lower one**, by 0.047 eV
  (`2027-01-02-rxn3-goes-in-two-steps.md`). Relaxing finds the nearest pass, not the lowest. Of the other
  candidates of this reaction, s1b passes at +1.182 eV, s5 has three negative modes, and s2 reached
  no pass within three rounds and stood at 3.6 eV. These three were run at the old tolerance. Relaxed
  to the end on two learned surfaces, eSEN and UMA (2026-12-29), s0 stayed the lowest: 0.69 eV on
  both, against 0.94 to 1.08 eV for s1b, s4 and s5, from the project's complex. s2 did not settle on
  either. These are estimates, not DFT.
- *Settled on 2026-12-30:* **the other three reactions are at the same tolerance now** (same document).
  The four barriers can be compared with each other.
- **What the vendor's optimisation converged to is not known.** We asked for the geometry on
  2026-08-25, and no answer is on record here. If it was s0, their run ended at the lower transition
  state and not in a wrong place.

## What follows for the pipeline

Two rules stand, and one default does not.

- *Connectivity decides, not energy.* This stands. rxn3 is no longer an example of it, because here
  energy and connectivity pick the same structure.
- *Connectivity is read on relaxed landings.* This stands. The default of 0.006 Ha/Å in
  `tsfind/certify.py` (`irc`) does not reach them on a surface this soft. 0.002 did.
- A landing should also be tested against what it is supposed to be: all four bonds, and an energy
  below the saddle. To call a side "reactant", the present test asks only whether the breaking bonds
  are still intact. That is how a point on the slope to the product became "reactant side".

No code is changed here. These are proposals.
