# Family transfer, gate 1: NEGATIVE — the surface is not learnable at this data/architecture scale

**Date:** 2026-07-25 · Design: `2026-07-25-family-transfer-design.md` (criteria pre-registered)

## Result

The founding-premise experiment stopped at gate 1, per its own rules. The holdout (rxn 7v) was
never touched — the failure is *within-family* generalisation, one level easier than transfer.

| attempt | val force-MSE (thr. 0.1) | rxn-5 barrier reproduction (thr. ±0.3 eV) |
|---|---|---|
| capacity ladder hs∈{16,32,64}, 60 ep | 0.161 / 0.130 / 0.123 | **+3.64** vs +1.79 (over by 1.85) |
| bounded retry: hs=32, 300 ep, energy×50, cosine lr | 0.137 (train: **0.069**) | **+1.13** vs +1.79 (under by 0.66) |

## Diagnosis (measured)

- **Overfitting, not capacity:** train/val force-MSE gap is 2×; the capacity ladder was nearly flat
  (0.16→0.13→0.12). 860 training examples over three 26–33-atom reactions is too few for this model
  class, and more epochs made validation *worse*.
- **Ridge distortion both ways:** with forces dominating the loss the barrier came out 2× too high;
  re-weighting energies flipped it to 40% too low. This is the SiHCl₃ smoothed-ridge failure,
  now quantified: the architecture cannot pin the ridge from this data.
- **Architecture context:** the model is 2 e3nn layers, lmax=1, tiny radial basis — built for a
  3-atom demo (HCN, 173 examples). Modern MLIPs (MACE/NequIP class: higher body order, deeper,
  lmax≥2) exist precisely because this generation plateaus far above chemical accuracy.

## What this does and does not say

- **Does:** ~1000 labels + the in-house 2-layer e3nn cannot produce a family surface accurate
  enough for TS search. The founding premise remains UNPROVEN — now with a measured reason.
- **Does not:** say family transfer is impossible. The costed path forward:
  1. **data**: 5–10k labels (40–80 GPU-h of relabeling — feasible; label generation is fully
     automated and by-product geometry is abundant);
  2. **architecture**: adopt a modern MLIP (external MACE, or upgrade: deeper, lmax=2, larger
     radial basis) — days of work, and the field's evidence says this matters more than data here.
- Honest economics: the experiment cost ~9 GPU-h + ~2 h engineering. The DFT pipeline remains the
  deliverable that works today (half-day/reaction, roadmap Tier 1 → 2–3 h).

## Decision point (for the project owner)

(a) invest in the scale-up (modern architecture + 10× data, ~1–2 weeks) and re-run this exact
pre-registered protocol; or (b) ship the DFT pipeline as the product and revisit ML when the
vendor's reaction volume justifies the training investment. Gate 1's design made this decision
cheap: it cost one GPU-day to find out, instead of discovering it after the holdout search.
