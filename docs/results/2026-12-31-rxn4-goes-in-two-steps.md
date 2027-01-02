# rxn4 goes in two steps, through a silicon with five bonds

**Date:** 2026-12-31 · **Reaction:** `rxn4_ring6_open_33` ("rxn 7" to the vendor and in every document
before 2026-09-04) · **Level:** wb97x + D3(BJ) / 6-311+G(d,p), one check at B3LYP-D3(BJ)/def2-TZVP ·
**Tolerance:** fmax < 0.0005 Ha/Å · **Script:** `first_step.py` in
<https://github.com/chihyu-wang-tsmc/tsfinder-gpu-tasks-rxn4> (H100 and H200, 104 card minutes) ·
**Replaces:** the reaction 7 verdict of
`2026-07-31-uncertified-intermediates-four-mechanisms-retracted.md`

## Result

1. The oxygen of the silanol, O13, binds the ring silicon Si10. The ring bond C1–Si10 is still there
   and the proton H18 is still on the oxygen. **Si10 now has five bonds, and this structure is a
   minimum.**
2. H18 moves from O13 to C1 while C1–Si10 breaks. This is s0, the champion, and it opens the ring.

Energies in eV, in brackets with zero-point energy:

| | vs separated reactants | vs reactant complex | negative modes |
|---|---|---|---|
| separated reactants | 0 | +0.607 (+0.574) | |
| reactant complex | −0.607 (−0.574) | 0 | 0 |
| first top | +0.082 (+0.168) | +0.689 (+0.742) | 1 |
| **five-coordinate intermediate** | **+0.024 (+0.134)** | **+0.631 (+0.708)** | **0** |
| second top, **s0** | **+0.936 (+0.898)** | **+1.543 (+1.472)** | 1 |

**The champion, its barrier and the advice to the process do not change.** s0 lies 0.854 eV above the
first top, so it decides the rate alone. From the intermediate the way back costs 0.057 eV (0.034 with
zero-point energy) and the way on 0.911 eV (0.764). At room temperature the intermediate falls apart
again within about a picosecond, and it does so some 10¹² times for every time it goes on. Making it a
little more stable would not make the reaction faster. The handle is s0. (Transition-state theory with
the prefactor kT/h and the barriers in brackets, without entropy: an order of magnitude, not a rate.)

The four changing bonds, in Å:

| | C1–Si10 | O13–H18 | C1–H18 | Si10–O13 |
|---|---|---|---|---|
| first top | 1.913 | 0.961 | 2.333 | 2.050 |
| **intermediate** | 1.940 | 0.970 | 2.376 | 1.859 |
| s0 | 2.457 | 1.070 | 1.589 | 1.732 |

## The evidence

The refinement of 2026-12-30 followed s0 down to the reactant side, and it stopped in the
five-coordinate structure with no negative mode. Four further calculations tested it:

| | question | energy (Ha) | fmax (Ha/Å) | negative modes | lowest frequencies (cm⁻¹) | on a denser grid |
|---|---|---|---|---|---|---|
| `middle` | is it a minimum? | −4233.352768 | 0.00010 | 0 | 33, 50, 57, 59 | 33, 49, 59, 65 |
| `s5` | what is candidate s5 the top of? | −4233.350659 | 0.00049 | 1 | −34, 40, 50, 61 | −38, 37, 53, 61 |
| `back` | which top does the intermediate itself lead back over? | −4233.350656 | 0.00036 | 1 | −50, 34, 50, 60 | −40, 35, 52, 59 |
| `middle_b3lyp` | is it there with July's DFT settings too? | −4233.645900 | 0.00048 | 0 | 22, 30, 51, 57 | 25, 29, 52, 58 |

- **Two independent ways lead to the same first top.** `s5` started from the drive seed, the last of
  this reaction's candidates. `back` started from the intermediate, pulled O13 away from Si10 in steps
  of 0.06 to 0.09 Å with everything else relaxed, and refined the highest point. In the two results no
  distance between two atoms differs by more than 0.04 Å, and the energies differ by 0.0001 eV.
- **Both sides of that top were followed.** One is the two molecules side by side (Si10–O13 3.13 Å,
  0.334 eV below). It was not relaxed further once it was past 3 Å. The other is the intermediate:
  within 0.05 Å and 0.0006 eV of `middle` from both starts, with no negative mode.
- **The minimum exists at both levels of theory.** At B3LYP-D3(BJ)/def2-TZVP it has Si10–O13 1.858 and
  C1–Si10 1.960 Å.

The first step along Si10–O13, with everything else only loosely relaxed (which is why its highest
point lies above the refined top):

| Si10–O13 (Å) | 1.86 | 1.92 | 1.99 | 2.06 | 2.15 | 2.24 | 2.33 | 2.42 | 2.51 |
|---|---|---|---|---|---|---|---|---|---|
| above the intermediate (eV) | 0.000 | 0.013 | 0.042 | 0.082 | 0.124 | 0.152 | 0.161 | 0.149 | 0.122 |

## Why July said that there is no such intermediate

On 2026-07-31 the project tested one structure of this kind at B3LYP-D3(BJ)/def2-TZVP. It had two
negative modes and slid back to the reactants when it was relaxed further. From that the document
concluded that the species does not exist and that the reaction is concerted. The level of theory is
not the reason for the difference, because the minimum is there at that level too. The structure was:

| at B3LYP-D3(BJ)/def2-TZVP | Si10–O13 (Å) | C1–Si10 (Å) | negative modes | above the deepest reactant complex (eV) |
|---|---|---|---|---|
| tested in July (relaxed to 0.006 Ha/Å) | 2.087 | 1.917 | 2 | 0.989 |
| the minimum | 1.858 | 1.960 | 0 | 0.827 |

July's structure lay 0.162 eV above the bottom of the well and outside it: when it was relaxed, it slid
back to the reactants. At the level used now, the top that separates the two sides is at 2.05 Å.

**The rule that July introduced stands: a minimum needs a Hessian with no negative mode.** This
species passes it. What does not follow is the reverse. One structure that fails the test says
something about that structure. It does not show that there is no minimum close by.

## The other three reactions

*Changed on 2027-01-02:* `rxn3` has a five-coordinate intermediate too, on a lower way than the one over s0
(`2027-01-02-rxn3-goes-in-two-steps.md`). For `rxn1` and `rxn2` none has been found, and their mechanism
stays as described.

- `rxn3`: until then nothing pointed to one. Two restrained drives in July, one from each end, found no well
  along O–Si, and the three DFT points of 2026-12-28 run downhill from s0 to the product. Both are still
  right for the places where they were made, next to s4 and on the way over s0.
- `rxn1`, `rxn2`: the relaxation that stopped in `rxn4`'s intermediate went through to the two separate
  molecules (`2026-12-30-four-champions-at-one-tolerance.md`). July's own evidence for `rxn2` is of
  the kind that failed here, one structure with two negative modes (O–Si 1.866 Å). A direct look from
  1.86 Å, as `middle` did it, has not been made for either.

## What this does not settle

- **The well is shallow.** 0.057 eV back over the first top, 0.034 with zero-point energy. DFT settings
  differ by much more than that: the intermediate lies 0.024 eV above the separated reactants here and
  0.553 eV at B3LYP-D3(BJ)/def2-TZVP. That there is a minimum is supported by both levels. How deep it
  is, is known at one level only. If it were gone, the reaction would go over s0 in one step with the
  same barrier.
- **No thermal corrections.** Entropy works against every structure in which the two molecules are
  joined, and it is not in these numbers.
- **Other conformers.** Only the path through s0 and s5 was followed.
- **The structures are not in `data/`.** They could not be copied off the machine that computed them.
  The script and its starting structures are in the repository named at the top.

## What follows for the pipeline

- `tsfind` could not have reported this. Its connectivity test calls a side "reactant" when the breaking
  bonds are still intact (`_side_class` in `tsfind/ensemble.py`, `irc` in `tsfind/certify.py`). In the
  intermediate they are, so `s0` was printed as connecting to the reactants, and `s5` failed in the
  first DFT batch because both its sides counted as reactant.
- **Proposal:** the test should also look at the forming bonds. A side with the old bonds intact and a
  new one already made is neither reactant nor product. It should be reported as a possible
  intermediate, and given a Hessian.

No code is changed here.
