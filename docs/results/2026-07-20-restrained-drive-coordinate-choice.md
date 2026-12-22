# A restrained drive must break the breaking bonds, not just form the forming ones

**Run date:** 2026-07-20 · **Level:** b3lyp-d3/def2-tzvp/RI on GPU · **System:** vendor reaction 4,
(SiCl₃)₂CH₂ + (CH₃)₃SiOH → (CH₃)₃SiO-SiCl₃ + CH₃SiCl₃ (26 atoms)

> **Scope.** A negative result from M20 stage 2/3, plus the cheap diagnostic that recovered from it.
> Applies to every four-center / σ-bond-metathesis reaction — which is all four vendor reactions.

## What was tried

The validated endpoints differ by 6.5 Å RMSD (the fragments sit in different relative orientations),
so linear interpolation between them is meaningless and a band start is unavailable. Instead the two
**forming** distances from the atom mapping were driven with harmonic restraints, relaxing the other
72 degrees of freedom on the real DFT surface at each of 9 points:

```
O5···Si6   3.797 -> 1.90     (siloxane Si-O forms)
H24···C10  3.654 -> 1.15     (C-H forms)
```

The profile rose monotonically to **+2.065 eV** at point 7 and then fell to −0.128 eV at point 8.
Point 7 was taken as the TS guess and handed to `refine_saddle`.

## The failure

The refinement converged (fmax 0.0144, 10 steps) — **backwards**:

| distance | drive top | after refinement | |
|---|---|---|---|
| O5–H24 | 1.051 | **0.963** | O–H reformed: intact silanol |
| Si6–C10 | 1.918 | 1.859 | intact |
| O5···Si6 | 2.138 | **2.931** | forming bond pulled apart |
| H24···C10 | 1.478 | **2.875** | forming bond pulled apart |

It slid back into the reactant complex, ending +0.141 eV above it. The classifier returned
`n_negative = 2`, but the whole spectrum is noise-level — `[-0.0052, -0.0014, -0.0007, 0.001,
0.0025, 0.003]`. These are soft intermolecular vdW wags in a floppy complex, not a reaction
coordinate. For contrast, the verified SiHCl₃ TS has a negative mode of **−0.225**, two orders of
magnitude larger. *A near-zero mode spectrum is itself a diagnosis: this geometry is nowhere near a
ridge, and the sign of a 0.005-magnitude eigenvalue carries no information.*

## Diagnosis

**Restraining only the forming bonds specifies the reaction incompletely.** The system's cheapest
response is to satisfy those restraints by shoving the two fragments together while keeping every
original bond intact — which is exactly what it did: at the "barrier top", O5–H24 was still 1.051 Å
against a 0.961 Å equilibrium, i.e. essentially unbroken. The +2.065 eV climbed was therefore
**steric repulsion, not reaction progress**, and releasing the restraints let it slide straight back.

The genuine transition was compressed into the single grid step between points 7 and 8, where
O5–H24 goes 1.05 → 2.42 Å. The drive stepped over it.

## The cheap recovery (142 s)

Both bracketing geometries were already computed, so the segment between them was sampled with
**single-point energies only — no relaxation**, 11 points at ~13 s each. That found an interior
maximum with all four bonds genuinely partial:

| | reactant | **t=0.30 max** | product |
|---|---|---|---|
| O5–H24 (breaks) | 0.961 | **1.451** | 2.419 |
| Si6–C10 (breaks) | 1.856 | **2.531** | 3.982 |
| O5–Si6 (forms) | 3.797 | **2.028** | 1.593 |
| H24–C10 (forms) | 3.654 | **1.310** | 1.088 |

Cost asymmetry worth internalizing: the bad guess cost **2.2 h** (refinement + certification) to
disprove; bracketing it cost **142 s**. Single-point energies along a suspect segment are almost free
compared to anything that relaxes, and should be run *before* committing a guess to the refiner.

## Rules adopted

- **Drive every bond the mapping says changes — breaking as well as forming.** Restraining only the
  forming bonds lets the system fake progress with compression. (Equivalently: use difference
  coordinates such as d(O–H) − d(H–C).)
- **Check the guess's geometry against the mechanism before spending a refinement on it.** At a
  genuine four-center TS all four distances are intermediate. "Forming bonds are short but breaking
  bonds are still at equilibrium" means the coordinate is incomplete, and is visible for free.
- **Read the eigenvalue magnitudes, not just the count.** `n_negative = 2` where every |λ| < 0.006 is
  a floppy complex, not a second-order saddle. The count alone would have suggested "wrong saddle";
  the magnitudes correctly said "not a saddle region at all".
- **Bracket with single points before refining.** A coarse relaxed drive can step over an abrupt
  transition; the check costs ~2 min against hours for a refinement.

## Incidental: M21 validated on first real use

The failed refinement was also the first production use of the Bofill Hessian update: **10 steps,
3 exact Hessians** instead of 10, saving ~1,090 gradient evaluations (~4 h of GPU time) on a 26-atom
system. The tool did its job; the input was wrong. Worth separating those two facts — the negative
chemistry result is not evidence against the optimization.
