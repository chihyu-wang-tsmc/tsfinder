# Bimolecular endpoints: never embed a multi-fragment SMILES as one conformer

**Run date:** 2026-07-20 · **Level:** b3lyp-d3/def2-tzvp/RI on GPU · **System:** vendor reaction 4,
(SiCl₃)₂CH₂ + (CH₃)₃SiOH → (CH₃)₃SiO-SiCl₃ + CH₃SiCl₃ (26 atoms)

> **Scope.** A methodology finding from M20 grounding, caught before it corrupted a TS search.
> Recorded because it will recur on every bimolecular reaction — which is all four vendor reactions.

## What happened

Endpoints were built by embedding each side's full mapped SMILES (two dot-separated fragments) as
ONE rdkit conformer, then relaxing on the DFT PES. Both endpoints "converged" cleanly (fmax 0.027,
86/85 FIRE iterations) — and the reaction energy came out **+1.97 eV (endothermic)**, contradicting
bond accounting (breaking O–H + Si–C, forming a strong siloxane Si–O + C–H should be ~1 eV
**exo**thermic).

The check that exposed it: relax all four molecules **separately** and compare sums.

| quantity | value |
|---|---|
| **separated-fragment reaction energy** | **−1.45 eV** (exothermic — matches bond accounting) |
| complex-based reaction energy | +1.97 eV ❌ |
| reactant complex "binding" vs separated fragments | **+2.42 eV** |
| product complex "binding" | **+5.84 eV** |
| min inter-fragment distance, both complexes | **1.53 Å** (a bond length, not van der Waals) |

## Diagnosis

rdkit's ETKDG places the fragments of a multi-fragment SMILES in one box with no notion that they
are separate molecules; MMFF and then the DFT relaxation drove them *into* each other. Both endpoints
are strained, tangled local minima — genuinely converged (fmax is small, the classifier machinery
would even call them stationary), just not the structures intended. A binding energy of **+2.4 / +5.8
eV** where van der Waals predicts −0.1 to −0.3 eV is the signature. The reported +1.97 eV reaction
energy was the difference of two corrupted numbers.

**They converged, so nothing crashed and nothing looked wrong.** Only a physically-motivated
cross-check (separated fragments, plus the sign expected from bond accounting) caught it.

## Rule adopted

For bimolecular reactions: **relax each fragment independently, then assemble the complex** —
placing the reacting atoms (read off the atom mapping) facing each other at a van der Waals
separation, and relaxing gently. Validate every assembled complex against the separated-fragment
sum: binding must land in the vdW range (≈ −0.1 to −0.4 eV). A large positive "binding energy" means
the geometry is tangled, not bound.

For reaction 4 the mapping gives a four-center σ-bond metathesis: O5–H24 and Si6–C10 break while
O5–Si6 and H24–C10 form, so the reactant complex wants O5 near Si6 **and** H24 near C10.

Relaxed fragment energies (b3lyp-d3/def2-tzvp, Ha), reusable for every reaction-4 run:
`(CH₃)₃SiOH −485.281123` · `(SiCl₃)₂CH₂ −3380.119648` · `(CH₃)₃SiO-SiCl₃ −2155.123673` ·
`CH₃SiCl₃ −1710.330405`.

**Bottom line:** cost of the lesson was ~1 h of GPU time; cost of missing it would have been a TS
search between two meaningless endpoints — and, given how convincing "both endpoints converged"
looks, quite possibly a reported result.

---

## Part 2 — the acceptance check was measuring its own noise floor

Applying the rule above did not immediately work, and the way it failed is worth as much as the rule.

**Attempt 1 (roll scan).** Fragment B was placed by scanning 24 roll angles about the bond axis at a
fixed 3.3 Å separation, keeping the widest gap. Reactant passed (binding +0.008 eV); product failed
(+0.172 eV) — its best-of-24 arrangement still started at a **1.57 Å** clash, because the bulky SiCl₃
and trimethylsilyl groups collide at every roll angle. The scan returned the least-bad clash, not a
clash-free structure.

**Attempt 2 (rigid-body placement).** Replaced the scan with a 6-DOF optimization of fragment B
against soft-sphere repulsion plus harmonic restraints pulling the two *forming* contacts (read off
the atom mapping) to a target distance. Geometrically this worked — both contacts hit target, no vdW
overlaps. The product got **worse**: +0.296 eV.

**The actual bug**, visible only in the iteration counts:

```
react: fmax 0.034->0.0297 (CONV) iters=10
prod:  fmax 0.026->0.0262 (CONV) iters=1     <- converged before doing anything
```

`fmax_tol` was **0.03**, but each fragment had itself only been relaxed to fmax 0.021–0.028. The
assembled complex therefore started *below* the convergence tolerance: the optimizer exited
immediately and **never relaxed the intermolecular arrangement at all**. Every binding energy
reported in attempts 1 and 2 was the energy of wherever the placer happened to put the fragments.

Re-relaxing the fragments from fmax 0.03 to 0.005 shows the scale of the contamination:

| fragment | ΔE, fmax 0.03 → 0.005 |
|---|---|
| (CH₃)₃SiOH | −0.028 eV |
| **(SiCl₃)₂CH₂** | **−0.120 eV** |
| (CH₃)₃SiO-SiCl₃ | −0.039 eV |
| CH₃SiCl₃ | −0.019 eV |

The residual left by the loose tolerance (up to 0.120 eV) is **the same size as or larger than the
binding energies being measured** (0.008–0.296 eV). The acceptance test could not have worked: both
"passes" and both "fails" were noise. A second, subtler error compounded it — restraining the forming
contacts to 3.05 Å put the fragments *inside* the vdW wall (Si+O contact ≈ 3.6 Å), so the placed
geometries were repulsive by construction.

**Attempt 3 (tight tolerance, 3.6 Å target, DFT free to move).** Fragments and complexes both relaxed
to fmax 0.005:

| endpoint | binding | final gap | FIRE iters |
|---|---|---|---|
| reactant complex | **−0.165 eV** | 2.88 Å | 38 |
| product complex | **−0.060 eV** | 2.87 Å | 42 |

Both in the vdW range, and the optimizer now does real work (38/42 iterations vs 10/1). The
consistency check that makes this believable rather than merely plausible: complex-to-complex
reaction energy is −1.26 eV and the separated-fragment reference is −1.36 eV, and the 0.105 eV
difference between them equals the difference of the two binding energies
(−0.060 − (−0.165) = +0.105) to 0.001 eV. Three independently computed quantities close.

## Rules added

- **A convergence tolerance must be tighter than the residual force in its own input.** Relaxing a
  complex to fmax 0.03 when its fragments carry fmax 0.028 is not a loose optimization, it is *no*
  optimization — and it reports `converged=True`.
- **An acceptance threshold must be checked against the method's noise floor before it is trusted.**
  A ±0.05 eV criterion evaluated with ±0.12 eV relaxation noise decides nothing. Had the product
  passed by luck at attempt 1, the error would have propagated into a TS search silently.
- Place assembled fragments at or slightly beyond vdW contact and let DFT pull them in; restraints
  are a starting guess, never a constraint carried into the relaxation.
