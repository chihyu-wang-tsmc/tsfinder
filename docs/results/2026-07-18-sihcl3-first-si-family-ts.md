# SiHCl₃ → SiCl₂ + HCl — second verified TS, first silicon-family TS

**Run date:** 2026-07-18 · **Labels/verdict:** pbe/def2-svp/RI · **System:** SiHCl₃ → SiCl₂ + HCl
(TCS decomposition — chlorosilane family from the vendor proposal) · **Found by:** grounded
eigenvector-following refiner on the DFT PES, started from the linear-path ridge crossing

> **Scope — read first.** Positive result with two deliverables: (1) a **verified TS** for the first
> silicon-family reaction (classifier: exactly one negative mode, minima-control machinery M16);
> (2) a **grounded saddle-refiner prototype** (Hessian mode-following / Newton) that closed in 4
> steps — the "plateau-robust saddle strategy" the SiH₄ result called for. Read the honest
> accounting: for THIS single reaction, the ML surface was **not** on the shortest path.

## Headline

**A true first-order saddle of the pbe/def2-svp surface, found in 4 refiner steps (19 min, 155
SCFs) and verified by the classifier:**

| check | value |
|---|---|
| stationary | **fmax 0.0142 Ha/Å** (tightest of the project; HCN's was 0.0331) |
| saddle signature | vib = [−0.2251, +0.04, …, +1.35] → **exactly 1 negative mode**, far above noise |
| geometry | Si–H 1.608, **H–Cl 1.607 (partially formed — genuine three-center)**, Si–Cl 2.583 Å |
| barrier | +2.50 eV vs SiHCl₃ (reaction +2.21 → reverse ≈ 0.3 eV) |
| refiner trajectory | E: 4.07 → 3.28 → 2.74 → 2.49 → 2.50 eV; λ_min stayed single-negative throughout |

## The grounded refiner (prototype)

At each step: projected Hessian (M16's trans/rot-complement machinery), eigendecompose, Newton step
per mode — **uphill along the single negative mode, downhill along the rest** — trust radius 0.25 Å,
eigenvalue floor 0.02 for flat modes. Started from the linear-path top (t=0.583, the grounded ridge
crossing). Converged fmax < 0.02 in 4 steps; every step kept n_neg = 1. Cost per step ≈ one
projected Hessian (2·3n gradient evals ≈ 3.5 min here).

## Why ML+NEB alone kept missing it (diagnosis chain, all grounded)

1. Round-1/2 pipeline (57+22 def2-svp labels, 0 SCF failures — M17 held): AL improved cineb fmax
   0.335 → 0.062, but the band's highest image sat PAST the saddle (H–Cl already 1.31 = formed).
2. Decisive test: 3000 cineb iterations → fmax stuck at 0.059 and the climbing image drifted
   FURTHER out (barrier estimate fell to +2.43 ≈ the reaction energy — descending the product tail).
   **Not an iteration budget problem: the ML surface's ridge is smoothed/misplaced**, and AL
   labeling "where the band went" reinforces the late region instead of the saddle region.
3. The refiner needs no ridge on a learned surface — it walks the REAL surface's curvature. 4 steps.

## Honest accounting

- **For a single small reaction, ML was not the shortest path.** Linear scan (13 SCFs) + refiner
  (155 SCFs) ≈ 170 SCFs total beats building a learned surface (~100 labels ≈ 100 SCFs + training +
  cineb + validation, and it still missed until refined). The ML case remains **amortization across
  a family** and bigger systems — unchanged, but this data point sharpens it.
- **Level of theory:** pbe/def2-svp. PBE typically underestimates barriers; the +2.50 eV is an
  internal claim about THIS surface, not chemical accuracy (lit. values for TCS decomposition run
  higher at better levels).
- The chlorosilane TS is CLEAN (grounded frac-occ 0.15–0.18 at the ridge) — unlike SiH₄ (1.72),
  whose label-quality wall stands. Family transferability of the ML surface remains untested.
- The refiner prototype lives in scratchpad; promoting it to `saddle/refine.py` with tests is the
  natural next milestone (start-point sensitivity, no-negative-mode starts, and trust-radius
  behavior all need pinning).

**Bottom line:** the project's second verified TS, on the vendor-relevant chlorosilane family, found
by a 4-step Hessian mode-following refiner grounded today. The two-stage picture is now concrete:
something cheap gets you near the ridge (linear scan sufficed here; ML earns its keep on families /
larger systems), and the refiner + classifier close and certify the last mile on the real surface.
