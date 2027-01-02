# Full re-certification at the vendor's level — and the "wrong place" identified

**Date:** 2026-08-31 · **Level:** wb97x + D3(BJ) / 6-311+G(d,p) (the vendor's stated PySCF recipe,
now the acceptance standard by the project owner's decision) · **Scripts:**
`research/study/p16_recertify_wb97x.py` (4.2 h), `p16b_irc_and_basin.py` (3.1 h) ·
**Method:** unchanged — the pipeline's stages 1–4 are level-free; only stage 0 (references) and
stage 5 (certification) carry the ruler and were redone. Every ensemble survivor was re-certified,
not just the old champions, because level shifts (~0.05 eV) are the size of the conformer gaps.

## Correction (2026-12-28): rxn 6's champion is s0, not s4

Full account in `2026-12-28-rxn3-s0-is-the-transition-state.md`. In short, everything below about rxn 6's s0 is
wrong, and the reasons are worth keeping:

1. **s0 connects.** The two landings quoted below were read at fmax 0.006 Ha/Å, while both were still on
   a slope. Relaxed to 0.002, one reaches the reactant and the other the product.
2. **Its connectivity does not depend on the functional.** It connects at B3LYP and at ωB97X.
3. **The gap of 0.071 eV was not settled.** Neither saddle had reached its top. Relaxed to 0.0005 Ha/Å,
   s0 lies 0.361 eV below s4.

| reaction | champion | `n_neg` | imag (cm⁻¹) | barrier vs separated | vs complex | IRC |
|---|---|---|---|---|---|---|
| rxn 6, as of 2026-12-28 | **s0** | 1 | −63 | **−0.092 eV** | +0.668 | connects ✓ |

The text below is left as it was written. Its row for s4 still describes s4, a real transition state
that is not the lowest one.

## Update (2026-12-30 and 12-31): the other three, relaxed to the end

Champions unchanged, all relaxed to fmax < 0.0005 Ha/Å like s0 above
(`2026-12-30-four-champions-at-one-tolerance.md`). These replace the barriers in the table below:

| reaction | champion | `n_neg` | imag (cm⁻¹) | barrier vs separated | vs complex |
|---|---|---|---|---|---|
| rxn 4 | s0 | 1 | −1233 | **+1.049 eV** | +1.755 |
| rxn 5 | s2 | 1 | −517 | **+0.465 eV** | +1.156 |
| rxn 7 | s0 | 1 | −871 | **+0.936 eV** | +1.543 |

rxn 7 "connects" below only in the sense that the breaking bonds are intact on the reactant side. That
side is a five-coordinate intermediate, and a second, lower transition state leads from it to the two
molecules (`2026-12-31-rxn4-goes-in-two-steps.md`).

## Update (2027-01-02): rxn 6 has a lower way than s0, in two steps

s0 is a real transition state, as the correction above says, but it is not the lowest. A wider search over
all four reactions found a way for rxn 6 that goes through a five-coordinate intermediate. Its highest
point, the first of two tops, lies 0.047 eV below s0 (`2027-01-02-rxn3-goes-in-two-steps.md`). For rxn 4,
rxn 5 and rxn 7 the search found nothing lower.

| reaction | highest point | `n_neg` | imag (cm⁻¹) | barrier vs separated | vs complex | IRC |
|---|---|---|---|---|---|---|
| rxn 6, as of 2027-01-02 | **first of two tops** | 1 | −66 | **−0.140 eV** | +0.621 | connects, in two steps |

## Certified results at the new level

| reaction | champion | `n_neg` | imag (cm⁻¹) | barrier vs separated | vs complex | IRC |
|---|---|---|---|---|---|---|
| rxn 4 — acyclic condensation | s0 | 1 | −1256.9 | **+1.085 eV** | +1.664 | connects ✓ |
| rxn 5 — 4-ring opening | s2 | 1 | −549.0 | **+0.486 eV** | +0.973 | connects ✓ |
| rxn 6 — 6-ring + HCl elim. | **s4** | 1 | −141.9 | **+0.339 eV** | +1.001 | connects ✓ |
| rxn 7 — 6-ring opening | s0 | 1 | −921.6 | **+0.944 eV** | +1.380 | connects ✓ |

All references re-certified `n_negative = 0` at this level (the rxn 5 complex first relaxed to a
saddle — the same failure mode the 2026-07-31 audit caught at B3LYP — and was descended and
re-certified, −0.024 eV below the saddle point).

Systematics vs the B3LYP-D3(BJ)/def2-TZVP numbers: all four barriers drop by 0.29–0.47 eV, in one
direction — a level difference (functional plus the smaller basis's larger BSSE on bimolecular
transition states), not a per-reaction disagreement.

## rxn 6: the vendor's "wrong place" now has a name and a verdict

> **Withdrawn on 2026-12-28.** See the correction at the top.

At this level the conformer saddle **s0 sits 0.071 eV *below* the true TS s4** — and its DFT IRC
lands on the **reactant side in both directions**:

```
s0 fwd: [0.967, 2.224, 1.977, 2.293]  breaking bonds intact, forming bonds unmade
s0 rev: [0.993, 2.547, 1.815, 1.953]  same
s4 fwd: [1.837, 3.740, 1.645, 1.301]  product   s4 rev: reactant side  -> CONNECTS
```

So at the vendor's level, **s0 is a genuine index-1 saddle, lower in energy than the reaction TS,
that connects nothing** — precisely the trap the connectivity screen exists for, and almost
certainly what their TS optimisation walked into. Their report of "converged to the wrong place"
was *correct observation*: the wrong place is real, certifiable, and energetically attractive.
**The reaction TS at their level is s4, at +0.339 eV vs separated reactants.**

## The B3LYP pending revision is superseded

> **Withdrawn on 2026-12-28.** The B3LYP adjudication was right, and it holds at this level too.

At B3LYP the 2026-08-13/14 adjudication found s0's relaxed IRC landing on the product side and its
eigenvector carrying the four-centre signature; at wb97x its IRC lands reactant-side. **s0's
connectivity is functional-dependent — it sits on the edge, which is what a −81 cm⁻¹ mode on a
near-degenerate conformer manifold looks like.** Since the acceptance standard is now the vendor's
level, the champion question is settled *at that level*: **s4, by connectivity**, despite ranking
second. The B3LYP revision recommendation (+0.892 → +0.857) is withdrawn as moot for the
deliverable; the record of both adjudications stands.

Two standing rules earn their keep again: ranking is advisory and connectivity decides; and
certificates do not transfer across levels — everything was re-certified, and two objects (rxn 4's
rotor conformer, rxn 5's complex) genuinely failed at the new level and were caught.
