# Benchmark final report — 8 reactions, closed 2026-07-24

> **SUPERSEDED IN PART, 2026-07-31 — the mechanism headline is retracted, not amended.** Reactions
> **5, 6 and 7 are all concerted**, not stepwise: no intermediate survives a Hessian (`n_neg` = 2, 1,
> 2 respectively), and every one slides 3.3–5.4 Å downhill when properly relaxed, releasing
> 0.84–1.14 eV. Reaction 6's barrier is **+0.892 eV**, not +1.331. Two published
> intermediate energies were also overstated by an under-converged relaxation: rxn 6 +0.230 → +0.030,
> rxn 7 +0.948 → +0.777. Reaction 4's contact pair is `n_neg = 3` — **four of four**, and **the zero
> of every barrier here is uncertified too**. See `2026-07-31-uncertified-intermediates-four-mechanisms-retracted.md`.
> Barriers in this table are separately superseded by the 2026-07-28 conformer audit.
>
> **Reaction 7 again, 2026-12-31:** it does go in two steps, through a five-coordinate intermediate that
> is certified now (`n_negative = 0`, `2026-12-31-rxn4-goes-in-two-steps.md`). The process advice below
> stays withdrawn: the second transition state is the higher one and sets the rate.
>
> **Reaction 6 again, 2027-01-02:** it goes in two steps too (`2027-01-02-rxn3-goes-in-two-steps.md`).
> There the first transition state is the higher one, and the intermediate comes after it. So the process
> advice stays withdrawn here as well.

**Level:** B3LYP-D3(BJ)/def2-TZVP/RI on GPU (vendor-specified) unless noted. Every claim below is
backed by: certification (n_negative via projected Hessian), an h-sweep where any mode approached
the counting threshold, and an IRC-style connectivity check. Full history in the per-reaction docs.

## Vendor deliverables — all four resolved

| reaction | atoms | barrier (fwd) | mechanism | certification |
|---|---|---|---|---|
| rxn 4: acyclic condensation | 26 | **+2.015 eV** | ~~stepwise (contact intermediate +0.405)~~ → the contact pair is `n_neg=3`, not a species (2026-07-31) | n_neg=1, h-stable, IRC ✓ |
| rxn 5: 4-ring opening | 27 | **+1.208 eV** (→ +1.005, audit) | ~~stepwise via **pentacoordinate Si** (+1.065); step 1 barrierless; TS2 rate-determining~~ → **concerted**: the intermediate is n_neg=2 and slides 5.4 Å / −1.144 eV to the reactant complex (2026-07-31) | n_neg=1, h-stable, IRC ✓ |
| rxn 6: 6-ring + HCl elim | 33 | ~~+1.331 eV~~ → **+0.892 eV** | ~~stepwise (contact intermediate +0.230)~~ → **concerted four-centre**; contact pair is +0.030, and the +0.846 "pentacoordinate intermediate" is n_neg=1, not a species (2026-07-31) | ~~candidate: n_neg=2~~ → n_neg=1, h-stable, IRC ✓ on the s4 conformer |
| rxn 7: 6-ring opening | 33 | **+1.617 eV** (→ +1.291, audit) | ~~stepwise via **pentacoordinate Si** (+0.948)~~ → **concerted**: that species is n_neg=2, and its energy was +0.777 not +0.948 (2026-07-31) | n_neg=1 (analytic, mode −0.213), h-stable, IRC ✓ |

**Headline for the vendor:**
1. ~~**None of the four reactions is the concerted four-center metathesis the atom mappings suggest.**
   All are stepwise; both ring openings proceed through a genuine pentacoordinate silicate. Process
   levers act on the intermediate (Lewis bases, solvent, substituents), not on a concerted TS.~~
   **RETRACTED — four of four tested (2026-07-31).** Every reaction tested *is* the concerted
   four-centre metathesis this line said none of them was, including both ring openings whose
   "genuine pentacoordinate silicate" was the finding's centrepiece:

   | intermediate | `n_negative` | free relaxation at `fmax_tol = 0.0015` |
   |---|---|---|
   | rxn 6, O–Si adduct (+0.846) | **1** | slides 3.591 Å, releases 1.012 eV → reactant side, −0.181 eV |
   | rxn 5, pentacoordinate Si (+1.065) | **2** | slides 5.375 Å, releases 1.144 eV → **the reactant complex**, −0.079 eV |
   | rxn 7, pentacoordinate Si (+0.948 → **+0.777**) | **2** | slides 3.324 Å, releases 0.841 eV → reactant side, −0.064 eV |
   | rxn 4, contact pair (+0.405) | **3** | slides 2.189 Å, releases 0.522 eV → reactant side, **−0.117 eV** |

   None was ever Hessian-certified; all were accepted on a converged force at `fmax_tol = 0.01`, which
   on a 26–33-atom system with soft torsions is satisfied far above the valley floor. **The process
   advice built on this finding — that the lever is intermediate stability rather than a concerted TS
   — is withdrawn.**

   Separately, **the zero of every barrier in this table is also uncertified**, and the error runs the
   other way. All three stored zeros have now been tested: reaction 5's is a minimum, **reactions 6's
   and 7's are saddles** (`n_neg = 1`, relaxing 0.192 and 0.212 eV lower), and reaction 4's geometry
   was never saved at all. A zero that is too high *understates* its barrier. Certifying the deepest
   reactant-side basin of each reaction (`.scratch/zero_close.py`), the complex-referenced barriers
   rise to **+1.716 (rxn 4), +1.084 (rxn 5), +1.117 (rxn 6), +1.503 eV (rxn 7)** — each higher than
   published by its reactant binding energy. But reaction 6's reactant side holds three certified basins inside
   0.044 eV, so a complex-referenced barrier is not uniquely defined at that scale, and reaction 4's is
   unrecoverable. Against **separated reactants** — unique, basin-free, the conventional bimolecular
   reference, matching the one the published reaction *energies* already use — the audited saddles give **+1.405 (rxn 4), +0.789
   (rxn 5), +0.735 (rxn 6), +1.229 eV (rxn 7)** (lowest certified monomer conformers). The published
   reaction *energies* are already separated-referenced, so this makes the report internally
   consistent. See `2026-07-31-uncertified-intermediates-four-mechanisms-retracted.md`.
2. **Ring-opening barriers order by strain release:** 4-ring +1.21 < 6-ring +1.62 < acyclic +2.02 eV.
3. **HCl elimination is kinetically cheaper than its thermodynamics suggests** — and by more than
   this line claimed: **+0.892 eV** against a −0.39 eV driving force (Si–Cl's low intrinsic barrier).

## In-house reactions — one resolved, three parked on a common wall

| reaction | status |
|---|---|
| SiHCl3 → SiCl2 + HCl | ✅ +2.50 eV (pbe/def2-svp era), verified |
| SiH4 → SiH2 + H2 | ⏸️ strong correlation at the TS (frac-occ 1.72) + plateau |
| Si2H6 → SiH4 + SiH2 | ⏸️ flat plateau; found saddle belongs to an H-bridged isomer channel |
| SiH2Cl2 → SiCl2 + H2 | ⏸️ reverse barrier ≈ −0.02 eV; ridge narrower than guess accuracy |

**Selection rule learned (3/3):** the reverse barrier, not system size, predicts difficulty for this
toolbox. The 26–33-atom vendor reactions (reverse barriers 1.6–3.5 eV) were all easier than the
5–8-atom eliminations (reverse ≈ 0).

## Prediction scorecard (kept honestly throughout)

- Within-family interpolations: **5/5** (ring-strain barrier ordering ×3, corrected-coordinate
  outcomes ×2).
- Cross-family/cross-mechanism extrapolations: **1/5** (Hammond reasoning failed twice; saturation
  and noise-vs-real intuitions failed).
- Conclusion, recorded as method: measurements carry the claims; chemical intuition is a hypothesis
  generator only.

## Cost

~55 GPU-hours total for the four vendor reactions + retrofits (see cost-ledger.md); rxn 7 — run
last with every rule in place — needed **zero rework**: endpoints, drive, refine, certification,
h-sweep and IRC all first-try. The process amortisation the roadmap promised is measurable: 12 h
(rxn 4, with 4 wrong diagnoses) → 6.4 h wall for rxn 7's compute with one clean pass.

## What's next

The family-transfer experiment (the project's founding premise): train one surface on part of a
family, find a held-out member's TS on it, certify on DFT. Training data (thousands of labelled
geometries) accumulated as a by-product of this benchmark. This decides consultancy vs product.
