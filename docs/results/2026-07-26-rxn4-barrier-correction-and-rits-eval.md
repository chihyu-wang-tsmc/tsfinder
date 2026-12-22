# rxn 4 barrier CORRECTED (+2.015 → +1.545 eV) + RitS evaluation on Si chemistry

**Date:** 2026-07-26 · Trigger: evaluating RitS (isayevlab, flow-matching TS generator) against our
four DFT-verified TSs.

## The correction

Refining all five RitS samples for rxn 4 revealed a **TS conformer ensemble spanning +1.545 to
+1.857 eV** — and our published +2.015 eV saddle lies ABOVE every one of them. The champion (s0):

| check | result |
|---|---|
| n_negative | **1** at h = 0.005/0.02/0.04 (reaction mode −0.322, stable) |
| IRC | fwd → reactant-side O–Si-associated intermediate (+0.895; original bonds intact); rev → product (−1.308). Same reaction. |
| reactant-side symmetry check | 4 perturb-and-relax complex variants all ≥ +0.03 eV above the reference — no cancelling conformer on the reference side |
| **corrected barrier** | **+1.545 eV** vs reactant complex (+1.38 eV vs separated fragments) |

**Methodological finding, bigger than the number:** single-conformer TS search — standard practice,
and what our hand-driven route did — overestimated this barrier by 0.47 eV (orders of magnitude in
rate at process temperatures). Multi-rotor bimolecular TSs need conformer sampling at the SADDLE,
not just at minima. Our original rotor scan explored one torsion in one basin; the ensemble spans
basins we never visited. The same audit is now OWED to rxns 5/6/7v (their RitS samples exist).

## RitS evaluation (vendor deliverable)

- **Guess quality on Si chemistry (Si is outside its CHNOSFP training set):** 15/20 samples across
  our four reactions reproduce the DFT four-center core to <0.3 Å (every reaction ≥2 such samples).
  Global RMSD 1.3–3.0 Å — cores right, periphery scrambled — which is exactly what a refiner needs
  and no more.
- **End-to-end architecture validated:** RitS guess → our refiner converged in 3 steps → our
  certification (h-sweep, IRC). The drive stage (3–7 h/reaction, twice a source of
  coordinate-choice errors) is obsolete for mapped reactions.
- **As a TS-conformer sampler it beat our pipeline's answer** — found the 0.47-eV-lower saddle our
  single-basin route missed. Generation is seconds; each refine+certify ≈ 1–2 h.
- **Blackwell deployment fix (their env pins break on sm_120):** requirements.txt → torch 2.7.0
  **+cu128** with data.pyg.org pt27cu128 extension wheels; install with uv's
  `--index-strategy unsafe-best-match`. Without this: `no kernel image` (stock pins) or
  `std::bad_alloc`/segfault (naive torch upgrade, ABI mismatch with compiled PyG extensions).
- Division of labour going forward: **RitS generates, our pipeline certifies.** Certification
  (n_neg=1, h-sweep, IRC) remains the moat — RitS samples included index-2 and index-4 saddles and
  a 0.31-eV spread; without certification a user cannot tell which sample to trust.

## Follow-ups opened

1. Conformer-ensemble audit of rxns 5/6/7v barriers (RitS samples in hand; ~1 GPU-day each).
2. If adopted at scale: fine-tune RitS on our Si-labeled data (the certified TSs + refine
   trajectories are exactly the OOD training signal it lacks).
