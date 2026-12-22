# Verified TS #3 — first vendor-scale transition state (26 atoms)

**Run date:** 2026-07-20 · **Level:** B3LYP-D3/def2-TZVP/RI on GPU (vendor-specified) · **System:**
vendor reaction 4, (SiCl₃)₂CH₂ + (CH₃)₃SiOH → (CH₃)₃SiO-SiCl₃ + CH₃SiCl₃ (26 atoms, vendor mapping)

> **The claim.** A four-center σ-bond-metathesis TS, certified `n_negative = 1` and shown stable
> across four finite-difference step sizes. Third verified TS in the project; the **first at vendor
> scale** — vendor-supplied atom mapping, vendor-specified level of theory, 26 atoms (previous two
> were 3 and 5 atoms). First of the 8-reaction vendor benchmark.

## The verified saddle

| quantity | value |
|---|---|
| reaction mode | **−0.460** (88.8% of the eigenvector on the 4 reacting atoms; H24-dominated) |
| n_negative | **1**, stable at h = 0.005 / 0.01 / 0.02 / 0.04 |
| fmax | 0.0031 |
| forward barrier (vs reactant complex) | **+2.02 eV** |
| reverse barrier (vs product complex) | **+3.27 eV** |
| consistency | barrier difference −1.26 eV = independently-computed complex reaction energy −1.26 eV |

Geometry — all four bonds partial, the signature of concerted four-center metathesis:

| bond | reactant | **TS** | product | role |
|---|---|---|---|---|
| O5–H24 | 0.961 | **1.232** | 2.419 | breaks |
| Si6–C10 | 1.856 | **2.256** | 3.982 | breaks |
| O5–Si6 | 3.797 | **1.771** | 1.593 | forms |
| H24–C10 | 3.654 | **1.351** | 1.088 | forms |

## The path was not the point — the four wrong turns were

Every stage cost at least one honest failure. This is the record, because the reusable knowledge is
in the failures, not the final number.

**Endpoints (3 attempts).** Documented separately
(`2026-07-20-bimolecular-endpoint-construction.md`): a tangled multi-fragment embed, then an
acceptance check whose convergence tolerance sat below its own input's residual force so it measured
noise, then the fix (fragments + complexes to fmax 0.005, place at vdW contact, let DFT relax).
Final binding −0.165 / −0.060 eV, self-consistent to 0.001 eV.

**TS guess (2 attempts).** Documented separately
(`2026-07-20-restrained-drive-coordinate-choice.md`): a drive restraining only the *forming* bonds
let the system fake progress by compressing while every original bond stayed intact; refining from
its top slid straight back to the reactant. The fix was to bracket the abrupt transition with
single-point energies (142 s) and take the interior maximum where all four bonds are partial.

**Certification (4 attempts) — the part this doc adds.**

| # | fmax | n_neg | what the spectrum said | my diagnosis | verdict on the diagnosis |
|---|---|---|---|---|---|
| 1 | 0.017 | 3 | −0.44, then two modes < 0.005 | "residual-gradient contamination, tighten fmax" | half right |
| 2 | 0.004 | 2 | −0.45, −0.0033, −0.0003 | "both soft modes are noise" | **wrong** — one collapsed, one didn't |
| 3 | 0.004 | 2 | −0.0033 barely moved | "FD Hessian can't resolve 1e-3" | **wrong** — stable across 4 step sizes |
| 4 | 0.003 | **1** | rotor scan → −0.0003 | "SiCl₃ rotor, enumerate it" | right |

**My hit rate on those diagnoses was 1 of 4.** Each was stated with confidence. What moved the work
forward was never the diagnosis — it was that each test was built to *falsify* it:

- The **FD-resolution test** (4 step sizes) killed diagnosis #3 outright: the −0.0014 mode moved only
  2.6×10⁻⁴ across an 8× change in h, so it was a *real* negative eigenvalue, not measurement noise.
  This is the same discipline recorded that morning ("validate a threshold against the method's noise
  floor") — applied here it told me *I* was wrong, which is the point of running it.
- The **eigenvector** named the culprit: 88.8% of the reaction mode on the reacting atoms, but the
  soft mode was 100% on Cl12/13/14 — the SiCl₃ on Si11, the *spectator* group. A rotor, not a
  reaction coordinate.
- The **rotor scan** (12 rigid single points, 3 min) found the C10–Si11 torsion minimum at 40°; the
  refined structure had been sitting on a torsional barrier. Rotating into the well dropped the soft
  mode from −0.0013 to −0.0003 and gave n_negative = 1.

The lesson that generalizes: a near-free rotor is an *enumeration* problem (3-fold symmetric, minima
120° apart), not a *search* problem. Pushing it with the generic Newton refiner wasted 1.7 h; the
3-minute torsion scan solved it. Use the classifier's eigenvector to tell the two apart.

## Why "stable across h" and not just "n_negative = 1"

Certification #4's spectrum still carried two nominally-negative eigenvalues below the 1e-3 threshold
(−0.00028, −0.00007). By this project's own morning rule, a verdict that depends on where the
threshold sits relative to the measurement's noise is not a verdict. So the same 4-step-size test
that *refuted* diagnosis #3 was re-run on the final geometry: n_negative = 1 at every h, the soft
modes never crossing the threshold (spread 1.9×10⁻⁴, ~2× clear). The claim rests on threshold- and
step-size-independence, not on a single lucky evaluation.

## Cost and tooling

- ~12 h GPU wall-clock end to end, dominated by the four certification Hessians (156 gradients each)
  and the two resolution sweeps (4 Hessians each).
- **M21 Bofill updates earned out on first production use**: across the four refinements, exact
  Hessians were 3 / 1 / 1 / 1 against step counts of 10 / 4 / 2 / 2 — roughly 2,000 gradient
  evaluations saved (~5 h). The tool worked on the first try; every failure above was input choice,
  not optimizer behaviour.

## What this does and does not establish

- **Does:** the toolbox (fragment-assembly endpoints → bracketed drive → refiner → rotor enumeration
  → classifier, all at B3LYP-D3/def2-TZVP on GPU) can locate and certify a real TS at vendor scale.
  One of eight benchmark reactions cleared.
- **Does not:** say anything yet about ML amortization. This was pure DFT, and the reaction-specific
  hand-holding (four diagnoses, a rotor scan) was substantial. What amortizes to reactions 5–8 is the
  *process knowledge* above, not a learned surface — the ML family-transfer premise remains untested.
