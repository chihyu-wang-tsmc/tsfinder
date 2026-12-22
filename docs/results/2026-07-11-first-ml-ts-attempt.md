# First ML-found-TS attempt — cineb on a learned HCN⇌HNC surface

**Run date:** 2026-07-11 · **Method:** CI-NEB on `MLPES` (trained `PESModel`) · **Level of labels:**
pbe/sto-3g/RI · **System:** HCN → HNC · **Model:** CI-size `PESModel` (hidden_scalars=4)

> **Scope — read first.** This tests whether a model trained on HCN⇌HNC reaction-region data yields a
> learned surface on which CI-NEB finds a **real** transition state, validated by evaluating the **DFT**
> force at the ML-proposed TS (no pre-converged DFT reference needed). It is an honest **negative
> result**: the ML-proposed TS is **not** a DFT stationary point. Reported because the *reason* it
> fails is precise and actionable.

---

## Headline

**The MLPES architecture runs, but a tiny model on naive reaction data learns the surface too
inaccurately for CI-NEB to find a real TS — the ML-proposed saddle has a large DFT force (1.42 Ha/Å).**

- **Architecture works, topology right:** cineb ran end-to-end on the learned surface; the ML TS
  energy is above both endpoints (a barrier top) and the geometry is bent (C–H 0.90, N–H 1.35,
  C–N 1.04 Å; H off-axis 0.55 Å).
- **But the surface is inaccurate:** held-out **force-MSE 0.974** (energy-MSE 0.029) on the reaction
  region — the model did not learn the forces. cineb did not converge on it (fmax 0.34, 500 iters).
- **The ML TS is not a real stationary point:** DFT `fmax` at the ML TS = **1.42 Ha/Å** (a real TS
  needs ≈ 0.001–0.05). Verdict: **not a real saddle.**

## Results

| geometry | ML energy (Ha) | DFT fmax (Ha/Å) |
|---|---|---|
| ML TS (from cineb) | +0.121 | **1.42** (not stationary) |
| reactant r0 (HCN) | −0.404 | 0.28 |
| product r1 (HNC guess) | −0.249 | **1.39** (not a minimum!) |
| path midpoint (naive interp) | +1.959 | **11.84** (unphysical) |

Held-out (reaction region): energy-MSE 0.029, force-MSE **0.974**. cineb-on-ML: not converged,
fmax 0.34, 500 iters. 44 labeled reaction-region geometries; total run 2795 s.

## Why it failed (precise, actionable)

1. **Model capacity too small.** A force-MSE of ~1 means the CI-size model (hidden_scalars=4) did not
   fit the reaction-region forces at all. The same model fits mild closed-shell PES well (multi-comp
   force-MSE ~4e-3); the reactive region (partial bonds, large force range) needs more capacity.
2. **Dataset quality is poor.** The path was a naive linear interpolation whose midpoint drags H
   through the C–N region (DFT fmax 11.84, energy +1.96) — unphysical high-force geometries that
   dominate the force loss and corrupt the learned surface.
3. **Endpoints are not minima.** The "product" HNC guess has DFT fmax 1.39 — far from a minimum. NEB
   holds endpoints fixed, so the band is anchored at a non-stationary point and cannot describe the
   true path. There is no geometry minimizer yet.

## What a real ML-found TS needs (next milestone)

- **Endpoint minimization:** a DFT (or ML) geometry optimizer to relax reactant/product to true minima
  before building the path/dataset.
- **A physical reaction dataset:** geometries from a real MEP (or filtered to physical forces), not a
  naive interpolation through nuclear near-coalescence.
- **More model capacity + force weighting + more training** so the reactive-region forces are actually
  learned (the mild-PES success does not transfer to partial-bond regions at this size).
- Only then is "cineb on MLPES finds a DFT-verified TS" achievable — and *then* the SCF-free speed of
  MLPES pays off.

**Bottom line:** the SCF-free ML saddle-search *pipeline* is sound (it runs, topology is right), but
the *learned surface* is not yet accurate enough for a real TS. The blocker is accuracy — model scale,
data quality, and endpoint relaxation — exactly the work the MLPES milestone deferred. No real ML TS
was found; this is reported as a negative result, not dressed up.
