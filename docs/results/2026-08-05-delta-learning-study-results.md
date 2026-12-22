# Δ-learning study results: foundation surfaces are locally faithful and globally unusable — and a small Δ-model cannot bridge that gap

**Date:** 2026-08-04/05 · **Design:** `docs/superpowers/specs/2026-08-04-delta-learning-study-design.md`
(pre-registered; all amendments dated and committed before the affected results were known) ·
**Holdout:** vendor reaction 7, honoured throughout · **Cost:** ≈ 11 GPU-h (budget 9; overrun = the
three harness bugs documented below).

## Verdict table (pre-registered gates)

| gate | test | result |
|---|---|---|
| G1 | mining yield ≥ 300 labelled triplets | **PASS** — 1010 (rxn4 180 / rxn5 412 / rxn6 418) |
| G2 | Δ-model beats zero-prediction baseline (amended pre-result) | **PASS, modest** — val force-RMSE 0.00538 vs baseline 0.00604 (−11%); ladder inverted at hs=64; hs=128 truncated |
| G3 | corrected fmax < 0.01 at held-in TSs | **FAIL** — 0.0275–0.0720 vs raw 0.0224–0.0794 (≈−10% on rxns 4/5, +23% on rxn 6) |
| G4 | transfer: corrected < raw at rxn 7 TS | nominal pass, **treated as no-transfer** — 0.0558 vs 0.0566 (−1.4%) |
| G5 | cold-start CI-NEB seed ≤ 0.5 Å on holdout | **FAIL** — 2.161 Å (raw AIMNet2: 1.888), phantom barrier +16.9 eV |
| G6 | DFT-refine the seed | **moot** — no valid seed to refine |

Hypotheses: H1 partially confirmed (the residual is learnable but the ceiling is low); H2, H3
**rejected**; H4 moot.

## The two findings that matter more than the gates

**1. The corrected surface is *locally faithful* everywhere we can check it.** At all four certified
TSs it is a near-stationary point (fmax 0.03–0.07). Scanned image-by-image along a warm band through
reaction 7's true TS, the reactant→TS half is quantitatively right:

```
img 0→5 (reactant → true TS): +0.00 +0.35 +0.91 +1.50 +1.55 +1.27 eV   ← smooth, physical
       corrected-surface barrier along the true channel: +1.27 eV  (B3LYP certified: +1.29)
img 6→9 (true TS → product):  +4.01 +14.54 +13.66 +2.58 eV             ← phantom wall
```

A surface that reproduces a held-out reaction's barrier to 0.02 eV along the true channel is not a
bad surface. It is a bad *search space*.

**2. Global band search fails on it regardless of starting point.** Cold-start IDPP CI-NEB locks
onto the interpolation path's phantom wall (+17 eV, 2.16 Å off). **Warm-started through the true TS
it fails worse** (climbing image dragged to 22.3 Å, +129 eV): CI-NEB's climbing image is chosen as
the highest-energy interior image, so any phantom on any segment of the band outcompetes the true
saddle, and FIRE dynamics then feed the band into the artifact region. This is the same pathology
this project already recorded for cold interpolation on DFT (rxn 6's IDPP-NEB divergence) — the NN
did not cause it; the NN made it cheap enough to observe in full, and added extrapolation walls of
its own. Three independent model families now show the same split:

| model | local (at certified TSs) | global (path search) |
|---|---|---|
| 540-point from-scratch equivariant | bad (0.15+ Ha/Å) | — |
| MACE-MP-0 (materials FM) | good (0.025–0.052) | band explodes |
| AIMNet2 (molecular FM) | good (0.022–0.079) | wrong channel |
| AIMNet2 + Δ (this study) | good (0.028–0.072), barrier +1.27 vs +1.29 | fails cold **and warm** |

## What a ~1.2k-point Δ-model can and cannot do (measured)

Can: shrink the *average* on-distribution force residual (−11% of an already-small 0.006 Ha/Å) and
hold the true-channel energy shape. Cannot: repair TS-tail errors (G3) or transfer them (G4), or
tame the off-path regions a global search wanders into (G5). The residual it must learn there is not
small or smooth — it is the NN's own extrapolation failure, which no amount of near-path data
teaches.

## Data recipe results (the paper's methods section)

- **Anisotropic Hessian-informed TS-region sampling: 120 samples, 0 nuclear overlaps** across three
  reactions (amplitude ∝ 1/√|λ|, min-pair reject at 0.7 Å). The isotropic Gaussian sampling it
  replaces produced 25 overlap artifacts in 1010 points, with catastrophic labels (forces to
  2.8 Ha/Å).
- **Three data-hygiene filters, each grounded in a measured failure:** nuclear-overlap drop
  (min-pair < 0.7 Å); failed-method band exclusion (84 points; drifting-fragment geometries cost
  99 s/label vs 14 s for physical points); an energy-channel guard (|e_res| > 0.5 eV contributes
  forces only — NN energies drift eV-scale on fragment-separated geometries while forces stay fine).
  One mined "path point" was the exploded MACE band geometry (+259 eV): source-semantic filtering
  matters, composition matching is not enough.
- **Residual-learning initialisation:** a learnable output scale (init 0.02) — the fresh-init
  network starts ~26× worse than predicting zero without it (measured val-fRMSE 0.19 vs 0.006).

## Harness bugs caught by cross-checks (kept because each is a reusable lesson)

1. Evaluation PES silently used scale=1.0 (default argument at the call site) → corrected fmax ≈ 2.0
   at every TS. Caught because a model with val-RMSE 0.005 cannot be 300× worse at the centre of its
   own upweighted training cloud. First-run G3/G4 "failures" were this bug, not the model.
2. pgrep self-matching (twice) — a watcher whose own command line contains the pattern it greps.
3. A log-flush race let a chain guard misread P2's success; and a stale MPS server broke
   cupy/torch coexistence (`cudaErrorDevicesUnavailable`).

## Conclusion, and the architecture it selects — SOLVED same day

One-shot ML proposal of transition states — however good the foundation model, with or without a
small Δ-correction — fails on these systems for a structural reason: **the search visits regions
the surface cannot be trusted in, and a band algorithm is only as good as its worst segment.** What
survives every test in this study is the *local* use of the learned surface with DFT certification
as the arbiter.

**The prescribed fix was implemented the same day and it works**: running the production
continuation search (restrained drive over the mapped forming bonds + Bofill refine) on the
corrected surface finds the holdout TS in 49 s with zero DFT (seed 0.149 Å), and DFT accepts it in
2 refine steps with a clean `n_negative = 1` certification — ≈33× cheaper than the classical
pipeline. The negative results in this document are that result's motivation section: they identify
*why* the search must be a continuation that stays in the surface's trust region. See
`2026-08-05-nn-pipeline-finds-holdout-ts.md`.
