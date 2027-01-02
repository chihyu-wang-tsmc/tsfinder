# rxn3 goes in two steps too, and its highest point lies 0.047 eV below s0

**Date:** 2027-01-02 · **Reaction:** `rxn3_ring6_elim_33` ("rxn 6" to the vendor and in every
document before 2026-09-04) · **Level:** wb97x + D3(BJ) / 6-311+G(d,p), unchanged · **Tolerance:**
fmax < 0.0005 Ha/Å · **Scripts:** `first_step.py` in
<https://github.com/chihyu-wang-tsmc/tsfinder-gpu-tasks-rxn3b> (H100 and H200, 97 card minutes), after
the wider search of <https://github.com/chihyu-wang-tsmc/tsfinder-gpu-tasks-recheck> · **Replaces:** the
barrier and the single step of `2026-12-28-rxn3-s0-is-the-transition-state.md`. What that document says
about s0 and s4 stands.

## Result

1. The oxygen of the silanol, O5, comes up to the ring silicon Si6 and binds it. Cl17 is still on the
   silicon and the proton H27 is still on the oxygen. **Si6 now has five bonds, and this structure is a
   minimum.**
2. Cl17 leaves and takes H27 with it, as HCl. The ring stays closed from beginning to end.

Energies in eV, in brackets with zero-point energy:

| | vs separated reactants | vs reactant complex | negative modes |
|---|---|---|---|
| separated reactants | 0 | +0.760 (+0.699) | |
| reactant complex | −0.760 (−0.699) | 0 | 0 |
| **first top** | **−0.140 (−0.044)** | **+0.621 (+0.655)** | 1 |
| five-coordinate intermediate | −0.301 (−0.195) | +0.459 (+0.504) | 0 |
| second top | −0.206 (−0.155) | +0.554 (+0.544) | 1 |
| s0, the answer until now, in one step | −0.092 (−0.001) | +0.668 (+0.699) | 1 |

**The barrier of `rxn3` is now that of the first top: −0.140 eV against separated reactants, +0.621 eV
out of the complex.** It replaces −0.092 and +0.668 eV. s0 is still a real transition state of this
reaction, only a slightly higher one.

**What controls the rate does not change.** The first top and s0 are the same event, the oxygen binding
the silicon. Their four changing bonds agree within 0.02 Å, and at both the proton has not moved yet.
They differ in how the rest of the two molecules is arranged. From s0 the way runs down to the product
without a stop, and from the new top it stops once.

From the intermediate the way back costs 0.161 eV (0.151 with zero-point energy) and the way on
0.095 eV (0.040). At room temperature the intermediate lasts for about a picosecond, and it goes on to
the product some 75 times for every time it goes back. It comes after the highest point, so making it
more stable would not make the reaction faster. (Transition-state theory with the prefactor kT/h and
the barriers in brackets, without entropy: an order of magnitude, not a rate.)

The four changing bonds, in Å:

| | O5–H27 | Si6–Cl17 | O5–Si6 | Cl17–H27 |
|---|---|---|---|---|
| reactant complex | 0.961 | 2.069 | 3.216 | 2.689 |
| **first top** | 0.966 | 2.170 | 2.029 | 2.246 |
| intermediate | 0.974 | 2.260 | 1.820 | 2.184 |
| second top | 1.026 | 2.648 | 1.759 | 1.835 |
| s0 | 0.965 | 2.190 | 2.018 | 2.259 |
| s4 | 1.005 | 2.521 | 1.803 | 1.904 |

## How it was found

Until now each champion had been picked from five generated guesses. The wider search gave each of the
four reactions 45 new ones (20 generated, 24 drawn at random, 1 from the drive), followed them on the
learned surface eSEN, and computed with DFT whatever could lie below the present champion.

- **`rxn1`, `rxn2`, `rxn4`:** nothing lower, and the search came back to the present champion. Their
  barriers stand.
- **`rxn3`:** a transition state 0.114 eV below s0. One of its sides was the product. On the other the two
  molecules were still joined, so it was the second of two steps, and the height of the first was not
  known. That is what was computed here.

How the result would be read was fixed before the run, in the README of the first repository named above.
A way counts only if it is complete, from the reactants to the product. Its barrier is its highest point.
The answer changes only if that point lies below s0.

## The evidence

| | question | energy (Ha) | fmax (Ha/Å) | negative modes | lowest frequencies (cm⁻¹) | on a denser grid |
|---|---|---|---|---|---|---|
| `middle` | is the joined structure a minimum? | −4233.364722 | 0.00008 | 0 | 22, 29, 35, 58 | 20, 34, 44, 60 |
| `back` | over which top does it lead back to the reactants? | −4233.358792 | 0.00014 | 1 | −66, 18, 47, 53 | −65, 22, 46, 51 |
| `second` | does the top of the wider search pass a second time? | −4233.361236 | 0.00004 | 1 | −144, 31, 35, 43 | −146, 32, 34, 45 |
| `model` | does another start lead to the same first top? | −4233.357919 | 0.00012 | 1 | −54, 31, 46, 49 | −52, 28, 47, 50 |

- **The first step is complete.** `back` started from the intermediate, pulled O5 away from Si6 in steps of
  0.05 to 0.10 Å with everything else relaxed, and refined the highest point. One of its sides is the
  intermediate: no distance between two atoms differs from `middle` by more than 0.02 Å, the energy differs
  by 0.0002 eV, and there is no negative mode. The other side is the two molecules next to each other
  (O5–Si6 3.03 Å, 0.442 eV below). It was not relaxed further once it was past 3 Å.
- **The second step starts from the same intermediate.** One side of `second` is the product, 0.699 eV
  below. The other was left where the wider search had stopped relaxing, at 0.002 Ha/Å: O5–Si6 1.812 Å,
  0.032 eV above `middle`. `middle` was relaxed from exactly that structure, in steps of at most 0.05 Å.
- **`model` is another way, not the same top.** It started from a pass that the wider search had found on
  eSEN. Distances between its atoms differ from those in `back` by up to 1.22 Å, and it lies 0.024 eV
  higher. It leads from the reactants (O5–Si6 3.01 Å, 0.464 eV below) to the product (0.478 eV below) in
  one step.

So three complete ways are known, and the lowest one decides:

| over | steps | highest point vs separated reactants | vs reactant complex |
|---|---|---|---|
| **`back`, then `second`** | two | **−0.140 (−0.044)** | **+0.621 (+0.655)** |
| `model` | one | −0.116 (−0.011) | +0.644 (+0.688) |
| s0 | one | −0.092 (−0.001) | +0.668 (+0.699) |

They lie within 0.047 eV of each other. That is the size of the shifts between two DFT settings (about
0.05 eV, `2026-08-31-recertification-at-vendor-level.md`), so another functional may order them
differently. Whichever is taken, the barrier out of the complex is 0.62 to 0.67 eV.

The first step along O5–Si6, with everything else only loosely relaxed (which is why its highest point
lies above the refined top):

| O5–Si6 (Å) | 1.82 | 1.87 | 1.93 | 2.00 | 2.07 | 2.16 | 2.25 | 2.34 | 2.43 | 2.53 | 2.62 | 2.71 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| above the intermediate (eV) | 0.000 | 0.018 | 0.062 | 0.128 | 0.214 | 0.309 | 0.399 | 0.470 | 0.515 | 0.533 | 0.528 | 0.505 |

## Why July said that there is no such intermediate

On 2026-07-31 the project looked for this species at B3LYP-D3(BJ)/def2-TZVP and did not find it. Two
structures with O5–Si6 at 1.93 and 1.95 Å had one negative mode each, and relaxing further led back to the
reactants. Two restrained drives along O5–Si6, one from each end, showed no dip. Two things are different
now, and which of them decides is not known:

- **The level of theory.** The minimum has not been tested at B3LYP. `rxn4`'s has been, and it is there at
  both levels.
- **The arrangement of the two molecules.** July looked next to s4. s4 has the bonds of the second top, as
  the table above shows, but at the level used now it lies 0.475 eV above it. At this level too, the way
  from s4 down to the reactants did not stop (2026-12-28), though in steps of up to 0.2 Å, which could pass
  over a shallow well.

**The rule that July introduced stands: a minimum needs a Hessian with no negative mode.** This one has
it, on two grids. What does not follow is the reverse. A structure that fails the test, or a scan
without a dip, says something about the place where it was made. It does not show that there is no
minimum elsewhere. `rxn3` is the second of the four reactions for which that conclusion was wrong.

## What this does not settle

- **The intermediate is shallow, and it is known at one level of theory only.** If it were gone at
  another level, the reaction would go over the first top in one step, with the same barrier.
- **There may be a lower way still.** Not every candidate that the wider search placed below s0 was
  refined. On the way described here there is little left to gain: its second top alone stands 0.554 eV
  above the complex, so a better first step could lower the barrier by 0.067 eV at most.
- **`rxn1` and `rxn2`** are the last two that are described as one step. No intermediate was found on
  their way, but nobody has looked for one directly. Now that both of the others have one, that is worth
  doing.
- **No thermal corrections.** Entropy works against every structure in which the two molecules are
  joined, and it is not in these numbers.
- **The structures are not in `data/`.** They could not be copied off the machine that computed them. To
  make them again, run the two repositories named at the top one after the other. The file for the
  vendor, `deliverable/vendor-level-wb97x/rxn6_ts_refined_s0.xyz`, is therefore still s0: a certified
  transition state of this reaction, but not the lowest one any more.

## What follows for the pipeline

- `tsfind` would have read this wrong, for the reason given in `2026-12-31-rxn4-goes-in-two-steps.md`.
  Its connectivity test calls a side "reactant" when the breaking bonds are still intact, and in the
  intermediate they are (O5–H27 0.974, Si6–Cl17 2.260 Å). The second top would have passed as a complete
  one-step reaction, with a barrier 0.067 eV too low. The proposal made there, to look at the forming
  bonds as well, now has a second case.
- Five guesses were too few for `rxn3`. Of the 45 new ones, 7 came down on eSEN to a pass as low as s0 or
  lower: 2 of the 20 generated and 5 of the 24 drawn.

No code is changed here.
