# First real diagnosis — GPU4PySCF DFT on RTX PRO 6000 Blackwell

**Run date:** 2026-07-06 · **Tool:** `gpu-dft-diagnose` · **Engine:** GPU4PySCF 1.7.4 / PySCF 2.13.1 · **GPU:** NVIDIA RTX PRO 6000 Blackwell (CUDA 13 driver)

> **Scope — read first.** This is a **performance diagnosis of single-point DFT**. Every
> calculation here is one SCF at a fixed geometry: **no transition states, no geometry
> optimization, no reaction paths, no Transition1x** — those are explicit non-goals of this
> tool and belong to a separate project. Nothing in this report is a chemistry result; it is
> only about *where the wall-clock time goes* and *whether/where further acceleration is
> justified*.

---

## Headline

**Diagnosis: Disease A** (single-point is the pain; scaling is not the pain at these sizes).

- The dominant cost is the `jk` stage (Coulomb **+ exact exchange**), a **mature-library**
  stage (cuBLAS/cutlass-class contractions).
- No fitted scaling exponent reaches the Disease-B threshold (a ≳ 2.7); the largest is ≈ 2.0.
- **A custom kernel is NOT justified** — `jk`/`diag` are library-covered and Amdahl-limited.
- **The cheap, real win is RI / density-fitting** (2–14× on GPU) plus the GPU itself (≈ 5–6×
  vs CPU at moderate size, growing with size). Both are zero-kernel.

---

## What was run

- **123 GPU single-points**: alkane C₂→C₂₀ (n=1..10), water (H₂O)₁→₂₀, linear acene 1→5 rings;
  functionals **PBE** (pure GGA) and **B3LYP** (hybrid); basis **def2-SVP** (full ladders) +
  **def2-TZVP** (spot-check, sizes 1–5); `df` on/off for the hybrid.
- **CPU baseline**: alkane C₂→C₁₂, PBE + B3LYP, def2-SVP, df=off (12 runs) for the GPU-vs-CPU
  comparison.
- Raw data: `assets/full-gpu-results.csv`, `assets/cpu-baseline-results.csv`.

---

## The exact-exchange bottleneck (the core finding)

Per-stage timing is honest-but-coarse: at verbose=5 GPU4PySCF reports `veff` (J+K+XC) and `vxc`
(XC), so `jk = veff − vxc`; `diag`/`df` are not separately timed and fall into `other` (never
fabricated). On the largest systems the hybrid `jk` (exact exchange) dominates completely:

| system (B3LYP, df=off) | N_bf | total | **jk fraction** | xc | other |
|---|--:|--:|--:|--:|--:|
| acene_r5 / def2-tzvp | 766 | 76.4 s | **91 %** | 4 % | 5 % |
| acene_r4 / def2-tzvp | 630 | 64.2 s | **91 %** | 4 % | 5 % |
| acene_r3 / def2-tzvp | 494 | 43.3 s | **92 %** | 4 % | 4 % |
| alkane_n10 / def2-svp | 490 | 20.7 s | 62 % | 18 % | 20 % |
| water_m20 / def2-svp | 480 | 14.7 s | 46 % | 26 % | 28 % |

PBE (no exact exchange) is more balanced (`jk` ≈ 50 %, `xc` ≈ 24 %). **Functional choice moves
the bottleneck** — exactly the effect the tool exists to surface.

---

## GPU vs CPU (measured, same configs)

alkane C₂→C₁₂, def2-SVP, df=off:

| N_bf | PBE CPU→GPU | B3LYP CPU→GPU |
|--:|--:|--:|
| 58 | 5.8→3.6 s = **1.6×** | 5.3→3.9 s = **1.4×** |
| 106 | 11.6→2.3 s = **5.0×** | 10.4→5.3 s = **2.0×** |
| 154 | 17.1→3.3 s = **5.2×** | 14.9→6.4 s = **2.3×** |
| 202 | 28.2→4.7 s = **6.0×** | 27.4→8.9 s = **3.1×** |
| 250 | 59.2→9.1 s = **6.5×** | 45.4→9.7 s = **4.7×** |
| 298* | 205→32 s = 6.4× | 63→17 s = **3.8×** |

Speedup **grows with system size** (small systems are GPU-overhead-bound). These are moderate
sizes (≤ 298 bf) — a **lower bound**; at the 766-bf systems above the GPU advantage is larger,
but CPU there is too slow to measure. *(\*C₁₂/PBE is a convergence outlier — see caveats.)*

---

## RI / density-fitting free win (GPU, B3LYP, df=off → df=on)

| system | df=off → df=on | speedup |
|---|--:|--:|
| alkane_n5 / def2-tzvp | 43.3 → 3.0 s | **14.3×** |
| acene_r5 / def2-tzvp | 76.4 → 9.3 s | **8.2×** |
| acene_r5 / def2-svp | 16.9 → 5.0 s | 3.4× |
| alkane_n10 / def2-svp | 20.7 → 10.3 s | 2.0× |
| water_m20 / def2-svp | 14.7 → 7.7 s | 1.9× |

**Stacked:** CPU-no-RI → GPU-with-RI is ≈ **22×** (e.g. alkane C₁₀: 45.4 s → ~2.1 s) — all with
**zero custom kernels**, just the right engine + one config flag.

---

## Fitted scaling exponents (per functional / ladder / basis / df)

Trustworthy ladders are **alkane** and **acene** (covalently connected, monotone). Selected:

| group | exponent | R² |
|---|--:|--:|
| pbe / acene / def2-tzvp / off | 1.18 | 0.977 |
| pbe / acene / def2-svp / off | 1.48 | 0.992 |
| pbe / alkane / def2-tzvp / off | 1.89 | 0.880 |
| b3lyp / acene / def2-tzvp / off | 1.30 | 0.997 |
| b3lyp / acene / def2-tzvp / on | 2.01 | 0.988 |
| b3lyp / alkane / def2-svp / off | 0.92 | 0.940 |

Full set of 18 groups in `results.md` / the CSV.

---

## Honest caveats (do not over-read the result)

1. **Below the asymptotic N³ regime.** Even at 766 basis functions the exponents are ~1–2, none
   near 3. GPU throughput + still-moderate sizes mean the cubic term has not overtaken the
   linear/overhead terms. **"Not Disease B" is established only for this size range** — a genuine
   test of N³ blow-up needs systems with several thousand basis functions.
2. **The water ladder is a poor scaling probe.** Monomers sit 3.2 Å apart and barely interact,
   so time-vs-N_bf is near-flat and noisy (exponents 0.03–0.66, R² as low as **0.008**). Its
   exponents are not meaningful. This is a finding about the *generator*: the non-interacting
   geometry makes water embarrassingly-parallel-like, not a scaling stressor.
3. **Two non-converged SCF outliers.** `alkane_n6 pbe/def2-svp` and `alkane_n5 pbe/def2-tzvp`
   both hit the 50-iteration cap; their times are inflated (e.g. C₁₂/PBE 32 s vs a ~10 s
   trend) and drag down the alkane/PBE fits (R² 0.69). A rerun should tighten the initial guess
   / convergence.

---

## Recommendation

- **Do not write a custom kernel.** The dominant stage is exact exchange (`jk`), which mature
  GPU libraries already cover; the Amdahl ceiling for accelerating it is modest (≈ 4× for the
  headline group) and the tool flags it as *not worth it*.
- **Turn on RI / density-fitting** for hybrids — the single biggest free lever (2–14×).
- **Use the GPU** — already ≈ 5–6× over CPU at moderate size, more at production size.
- **If** a future target is genuinely large (thousands of basis functions) and gapped, *then*
  re-run this harness at that scale to test for Disease B (N³) before considering linear-scaling
  / sparse work — with its own spec.

## Not concluded here

- Whether any *real target system* is Disease B — needs a much larger run.
- Anything chemical: **no transition states, no reaction energetics, no accuracy benchmark.**
  Those are separate projects with their own specs.

![log-log time vs N_bf](assets/full-scaling.png)
![stacked stage fractions](assets/full-stack.png)
