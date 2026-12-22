# Acceleration roadmap — from half-a-day per reaction to minutes

**Date:** 2026-07-24 · Written for the vendor question "can this be faster?" All numbers below are
measured on this project's runs (see `cost-ledger.md`), not estimates from literature.

## Where a "half day" actually goes (33-atom reaction, measured)

| stage | share | driver |
|---|---|---|
| relaxed drive (13 points) | ~32% | sequential restrained minimisations |
| Hessians (refine + certify + h-sweep) | ~43% | each = 2·3n gradient solves; 54 min at 33 atoms |
| IRC + misc | ~15% | two minimisations |
| one-time mistakes | ~10% | already amortised into rules |

Root cause of the Hessian cost: the gradient is analytically cheap (envelope theorem — one SCF), but
the Hessian needs the electronic response and the backend's analytic implementation is broken
(violates translational invariance; guarded off in M22), forcing 2·3n finite-difference solves. Each
solve is latency-bound on GPU (small kernels; the 96 GB card runs at ~0.1% of peak FLOPs during
DFT), which is why raw GPU power alone does not help — and why CUDA MPS concurrency (M23, 2.2×)
does.

## Tier 1 — cheap, certain, no new science (≈3–4× compound; "half day" → 2–3 h)

| lever | speed-up | status |
|---|---|---|
| SCF warm-start from neighbouring geometry (M24) | ~1.7× on everything | profiled (11 → ~4 iterations); ~50 lines + a guard against the strong-correlation trap seen on SiH₄ |
| coarser drives + single-point bracketing | ~2× on the drive stage | proven on rxn 4 (bracket costs 3 min) |
| h-sweep only when a mode is near threshold | saves 0–4 Hessians | implemented in the chlorosilane runner |
| batch-of-reactions concurrency | ~3× **throughput** (not latency) | zero new code; 96 GB fits 3–4 small-system pipelines under MPS |

## Tier 2 — moderate effort, attacks the Hessian itself (≈5–10× further)

- **Learned saddle-index predictor**: most Hessians exist only to count negative eigenvalues.
  Train a surrogate geometry → (lowest eigenvalues); use it to screen; run the real Hessian once,
  at the end, for the claim. Training labels are a free by-product (every Hessian this project ran
  is one). Honesty is preserved: certification never rests on the surrogate.
- **GPR surrogate loop (learning-accelerated search)**: fit a Gaussian process on-the-fly; take
  most optimizer steps on the surrogate; validate on DFT only at its suggestions. Literature
  precedent: 5–10× fewer true evaluations for NEB-type searches. Needs no pre-existing dataset.
- ~~**Upstream fix of gpu4pyscf's analytic Hessian**~~ — **DELIVERED 2026-07-30, and there was
  nothing to fix upstream.** The XC grid response was implemented all along behind
  `Hessian.grid_response`, which we had left at its default `False`. Enabling it drops ‖H·t‖ from
  0.29 to 3.5e-07 Ha/Å² and certification from 966 s to 194 s at 26 atoms (~20× on a soft-mode case,
  where finite differences also needed a 4-point h-sweep). All four stored TSs re-certified
  unchanged. See `2026-07-30-analytic-hessian-grid-response.md`.

## Tier 3 — structural: the ML surface (minutes per reaction; the project's original premise)

Replace the 27-second DFT black box with a learned potential (~1 ms/eval): the entire pipeline
(drive, refine, even stochastic searches that are unaffordable on DFT) runs on the surface; DFT is
kept only for final certification. This is the only route to minutes-per-reaction. Its premise —
that one surface transfers across a reaction family — is **untested**; the training data
(thousands of labelled geometries) has accumulated as a by-product of this benchmark. The family-
transfer experiment is the next major phase and decides whether this project is a consultancy or a
product.

Note the alignment: the same latency-bound property that caps GPU benefit for DFT is what makes the
GPU *ideal* for the ML surface (large dense tensor ops, few kernels).

## Recommended sequence

1. finish the 8-reaction benchmark (running),
2. Tier 1 this week — certain 3–4×,
3. the family-transfer experiment — Tier 3's premise, answered with data already in hand.
