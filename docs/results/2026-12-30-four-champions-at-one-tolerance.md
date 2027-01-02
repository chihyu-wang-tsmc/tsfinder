# All four champions relaxed to one tolerance: no champion changes, the barriers move a little

**Date:** 2026-12-30 · **Reactions:** `rxn1` to `rxn4` ("rxn 4" to "rxn 7" to the vendor and in every
document before 2026-09-04) · **Level:** wb97x + D3(BJ) / 6-311+G(d,p), unchanged · **Tolerance:**
fmax < 0.0005 Ha/Å for every transition state and every reactant, ten times tighter than on
2026-08-31 · **Script:** `refine.py` in <https://github.com/chihyu-wang-tsmc/tsfinder-gpu-tasks-refine>
(four 80 GB A100s, 201 card minutes) · **Updates:** the barriers of
`2026-08-31-recertification-at-vendor-level.md`

> **Update, 2027-01-02: `rxn3` has a lower way than s0**, in two steps: −0.140 eV against separated reactants
> and +0.621 eV against the complex, instead of −0.092 and +0.668 (`2027-01-02-rxn3-goes-in-two-steps.md`).
> It came out of a wider search over all four reactions. For `rxn1`, `rxn2` and `rxn4` that search found
> nothing lower, so their numbers below stand.

## Result

Barriers in eV:

| | vendor's number | champion | **vs separated reactants** | on 08-31 | **vs reactant complex** | on 08-31 |
|---|---|---|---|---|---|---|
| `rxn1` acyclic condensation | rxn 4 | s0 | **+1.049** | +1.085 | **+1.755** | +1.664 |
| `rxn2` 4-ring opening | rxn 5 | s2 | **+0.465** | +0.486 | **+1.156** | +0.973 |
| `rxn3` 6-ring + HCl elimination | rxn 6 | s0 | **−0.092** | +0.339 (s4) | **+0.668** | +1.001 (s4) |
| `rxn4` 6-ring opening | rxn 7 | s0 | **+0.936** | +0.944 | **+1.543** | +1.380 |

**The champions are the ones named on 2026-12-28, and the four barriers can now be compared with each
other.** Measured from the separated reactants, the barriers of `rxn1`, `rxn2` and `rxn4` fall by
0.036, 0.021 and 0.008 eV. Measured from the reactant complex they rise by 0.091, 0.183 and 0.163 eV,
because the complex had further to fall than the transition state. The order of the four reactions is
the same on both references.

Each champion has exactly one negative mode, counted without a threshold and on two integration
grids. These are potential energies, with no zero-point, thermal or counterpoise correction.

**One side did not go where it was expected.** `rxn4`'s s0 does not come down to the reactants. It
comes down to a minimum in which the silicon has five bonds. That is the subject of
`2026-12-31-rxn4-goes-in-two-steps.md`.

## How far everything still had to fall

From the 08-31 structures, in eV:

| | `rxn1` | `rxn2` | `rxn3` | `rxn4` |
|---|---|---|---|---|
| transition state | 0.060 | 0.027 | 0.358 | 0.020 |
| reactant complex | 0.151 | 0.210 | 0.109 | 0.183 |
| separated reactants | 0.024 | 0.006 | 0.011 | 0.011 |
| binding of the complex, now | 0.706 | 0.691 | 0.760 | 0.607 |

The separated reactants were almost relaxed already, and the complexes were not. This is the reason
the project quotes its barriers against separated reactants first
(`2026-07-31-uncertified-intermediates-four-mechanisms-retracted.md`), and it holds here again.
`rxn3` is from 2026-12-28.

## Energies and modes

| | energy (Ha) | fmax (Ha/Å) | negative modes | lowest frequencies (cm⁻¹) |
|---|---|---|---|---|
| `rxn1` s0 | −3865.093472 | 0.00007 | 1 | −1233, 28, 49, 56 |
| `rxn1` complex | −3865.157950 | 0.00046 | 0 | 26, 44, 47, 52 |
| `rxn2` s2 | −2983.900772 | 0.00017 | 1 | −517, 33, 53, 65 |
| `rxn2` complex | −2983.943249 | 0.00038 | 0 | 25, 45, 49, 59 |
| `rxn3` s0 | −4233.357050 | 0.00041 | 1 | −63, 37, 47, 55 |
| `rxn3` complex | −4233.381597 | 0.00022 | 0 | 23, 33, 40, 47 |
| `rxn4` s0 | −4233.319277 | 0.00009 | 1 | −871, 29, 50, 56 |
| `rxn4` complex | −4233.375967 | 0.00014 | 0 | 10, 26, 31, 55 |
| silanol | −485.175613 | 0.00037 | 0 | 122, 149, 183, 191 |
| acyclic disilane | −3379.956407 | 0.00006 | 0 | 34, 56, 82, 117 |
| 4-ring | −2498.742245 | 0.00029 | 0 | 29, 86, 119, 134 |
| 6-ring | −3748.178048 | 0.00041 | 0 | 56, 58, 75, 93 |

On the denser grid the four transition states give −1236, −524, −65 and −875 cm⁻¹ and no second
negative mode (`rxn3`'s was counted on 2026-12-28).

The frequencies of 08-31 were −1256.9, −549.0 and −921.6 cm⁻¹ for `rxn1`, `rxn2` and `rxn4`. They
belong to the 08-31 structures, which were not at the top yet. They are also about 1 % too small in
size, because the project's conversion projects out translation and rotation without weighting by
mass. The frequencies above use the standard conversion.

## Where the two sides go

| | product side | reactant side |
|---|---|---|
| `rxn1` s0 | product, 0.945 eV below | two molecules side by side (O–Si 2.860 Å), 1.625 eV below, no negative mode |
| `rxn2` s2 | product, 1.752 eV below | two molecules side by side (O–Si 3.188 Å), 1.157 eV below, no negative mode |
| `rxn3` s0 | product, 0.728 eV below | two molecules side by side, 0.498 eV below (2026-12-28) |
| `rxn4` s0 | product, 1.201 eV below | **five-coordinate silicon** (O–Si 1.859 Å), 0.911 eV below, no negative mode |

In `rxn1`, `rxn2` and `rxn4` the product side was stopped as soon as it was the product, so those
energies are not the depth of the product. Their reactant sides were relaxed to the bottom.

## `rxn3`'s archived coordinates have their own Hessian now

This was the first open point of `2026-12-28-rxn3-s0-is-the-transition-state.md`. Computed on the
archived files themselves, s0 has one negative mode (−63, 37, 47, 55 cm⁻¹) and the reactant complex
has none (23, 33, 40, 47). Their energies agree with the first machine to 0.05 and 0.03 meV.
`deliverable/vendor-level-wb97x/rxn6_ts_refined_s0.xyz` is certified as it stands.

## What the files in `deliverable/` hold

The refined coordinates of `rxn1`, `rxn2` and `rxn4` could not be copied off the machine that computed
them. `rxn4_ts_s0.xyz`, `rxn5_ts_s2.xyz` and `rxn7_ts_s0.xyz` are therefore still the 08-31
structures, 0.54, 0.17 and 0.22 Å (RMSD) away from the refined ones. Whoever verifies those files
gets the 08-31 energies and frequencies, not the ones on this page. `expected_values.json` lists both.
To make the refined structures again takes 43, 42 and 63 minutes on one 80 GB card, from the script
and the starting structures in the repository named at the top.

## What this does not settle

- *Settled on 2027-01-02, as far as 45 more guesses for each reaction can settle it:* **there may be lower
  transition states.** Relaxing finds the nearest top. The other candidates of
  `rxn1`, `rxn2` and `rxn4` were not refined with DFT. Relaxed to the end on two learned surfaces,
  eSEN and UMA (2026-12-29), none of them came out below the champion of its reaction, except
  `rxn4`'s s5, which is the top of another step. That covers only the few candidates tried until then. A
  wider search over all four reactions
  (<https://github.com/chihyu-wang-tsmc/tsfinder-gpu-tasks-recheck>) has since found a lower way for
  `rxn3` and nothing lower for the other three (`2027-01-02-rxn3-goes-in-two-steps.md`).
- **For `rxn1` and `rxn2` no intermediate was found on the way, but nobody has looked for one
  directly.** The relaxation that stopped in `rxn4`'s intermediate went through to the two molecules
  here. It takes steps of up to 0.2 Å, so it could pass over a shallow well. UMA has a five-coordinate
  minimum for `rxn1` (O–Si 1.87 Å), which is no evidence for DFT, only a reason to look. The test is
  the one done for `rxn4`: start at 1.86 Å and relax in small steps.
