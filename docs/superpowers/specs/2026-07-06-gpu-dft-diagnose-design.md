# Design — `gpu-dft-diagnose`

A **measure-first** profiling & scaling harness for GPU4PySCF. It does not accelerate
DFT — it **diagnoses** *why* DFT is "not fast enough" so effort is invested in the right
place. The three diagnoses have mutually-exclusive cures; picking wrong wastes the work.

- **Disease A — single-point is slow.** Cure: cheaper method / RI / COSX. Custom kernels
  are Amdahl-limited, usually not worth it.
- **Disease B — system too large (N³ blow-up).** Cure: lower the scaling (linear-scaling
  DFT; sparse kernels only if gapped). The one case where custom kernels are the right move.
- **Disease C — too many calculations.** Cure: throughput (multi-GPU). Kernels useless.

**Hard rule:** no custom kernel is written until this harness reports a stage with **both**
(a) a large time fraction `p` **and** (b) poor coverage by existing libraries. Everything
downstream is gated on this report.

**Explicitly NOT this project:** TS-search pipeline; Transition1x; any accuracy
benchmarking; any kernel writing or optimization.

---

## Environment (this machine)

- GPU: **NVIDIA RTX PRO 6000 Blackwell Server Edition**, 96 GB, driver 580 / CUDA 13.0.
- Python 3.12, `uv` 0.9.10. No system CUDA toolkit (fine — GPU4PySCF wheels bundle runtime).
- **Risk:** Blackwell (sm_120) + CUDA 13 is new. `gpu4pyscf-cuda12x` wheels run on the
  CUDA-12 runtime, which the CUDA-13 driver is backward-compatible with. Should work; it is
  the primary execution risk. The engine-agnostic core is CPU-testable so a GPU hiccup never
  blocks the analysis/report code.

---

## Goals / Non-goals

**Goals**
- G1. Run GPU4PySCF single-point DFT over size-controlled ladders; record total + per-stage
  wall-time, SCF iters, `N_bf`, `N_atom`, peak memory.
- G2. Fit the scaling exponent (log-log slope of time vs `N_bf`) for total and per-stage, for
  a pure GGA and a hybrid (bottleneck shifts to exact exchange).
- G3. Per-stage time fractions at the largest sizes; Amdahl ceiling per stage.
- G4. Emit a diagnosis (A/B/C) with dominant stage, Amdahl ceiling for any kernel target, and
  a concrete recommendation.
- G5. CPU-PySCF baseline (small sizes) → GPU-vs-CPU speedup already obtained for free.

**Non-goals:** no kernels, no optimization, no TS search / reaction chemistry / Transition1x,
no accuracy benchmarking (energies checked only for sanity/consistency).

---

## Decisions (locked in brainstorming)

1. **Stage timing = logger-parse.** Run SCF at `verbose≥5`; a log-capture handler collects
   PySCF/GPU4PySCF's own timestamped lines (`CPU time for vj and vk`, `veff`, `eig` /
   `scf_diis`, `df` build, …); timestamp diffs populate a `StageTimings` dataclass
   (`jk`, `diag`, `xc`, `df`, `other`). Unmatched wall-time → `other`, **never fabricated**.
   Parser patterns are defensive: an unknown GPU4PySCF version simply routes more time to
   `other`, which the report flags. A thin `xc` wrapper is the only fallback, used only if
   the log does not split `xc` out — confirmed against the real install before being relied on.
2. **Third ladder = linear acenes** (benzene → naphthalene → anthracene → …). Chosen over a
   peptide because acenes have a shrinking HOMO-LUMO gap with length — directly relevant to
   the disease-B "gapped systems / sparse kernels" discussion.
3. **RDKit = optional refiner, not a hard dep.** Generators build idealized geometries
   analytically (deterministic → tests need neither GPU nor RDKit). If RDKit is present, an
   `embed=True` flag re-embeds/MMFF-optimizes. Tests use the analytical path.
4. **Two-phase build order.** Engine-agnostic core + CPU-PySCF runner first (all pytest green,
   no GPU); then the GPU4PySCF backend behind the same `runner` interface. GPU path validated
   manually on this box, not in CI.
5. **Config-driven run budget.** `run` takes a YAML matrix (sizes × functionals × basis × df).
   Default matrix: alkanes n=1..10 (→C20) & waters m=1..20 on def2-SVP; def2-TZVP spot-check
   on the smaller half; **PBE** + **B3LYP**; df on/off for the hybrid. No hardcoded ceiling.

---

## Architecture

```
gpu_dft_diagnose/
  systems/      geometry.py (idealized builders, RDKit-optional) + ladders.py (alkane, water, acene)
  runner/       driver.py (single-point SCF) + timing.py (logger-parse StageTimings) + backends.py
  analyze/      scaling.py (log-log fit) + amdahl.py + classifier.py (A/B/C)
  report/       csv.py + markdown.py + plots.py
  cli.py        argparse: run / analyze / report
tests/
out/            results.csv, results.md, plots/, per-run logs
```

`systems/`, `analyze/`, `report/` are engine-agnostic (no PySCF import) so the classifier and
plots are testable without a GPU. All PySCF / GPU4PySCF calls live behind `runner/`.

### `systems/`

Each generator returns a `System(xyz, n_atom, formula, label, size)` and, after a mol build,
`N_bf` for the chosen basis. Fit primarily against `N_bf` (basis functions drive cost),
secondarily `N_atom`.

- **Alkane** `C_{2n}H_{4n+2}`, n=1..10 — all-anti zig-zag, idealized bond lengths/angles.
- **Water cluster** `(H2O)_m`, m=1..20 — non-overlapping placement, O–H ≈ 0.96 Å.
- **Acene** — linear fused-benzene ring ladder.

Generators assert correctness: formula, sane bond lengths, no atom overlaps.

### `runner/`

For each `(system, functional, basis, df_on)`:
- Build `mol`; run single-point SCF (RKS default for these neutral closed-shell ladders;
  UKS supported). `.density_fit()` when `df_on`.
- Emit one `RunRecord`: total wall-time, `StageTimings`, SCF iter count, `N_bf`, `N_atom`,
  peak GPU memory, functional, basis, df flag, engine + versions, GPU model, energy.

`StageTimings` stages: `jk` (Coulomb J + exact-exchange K / 2e-integral work — the hybrid
bottleneck), `diag` (Fock diagonalization / linear algebra), `xc` (grid XC eval), `df`
(density-fitting build), `other` (honest remainder). `backends.py` selects `cpu` (plain
PySCF) or `gpu` (GPU4PySCF) behind one interface; the CPU baseline runs the small end of each
ladder for the free GPU-vs-CPU speedup.

### `analyze/`

- **Scaling fit** — `log(time) = a·log(N_bf) + b` for total and each stage, per functional;
  report exponent `a` with R².
- **Stage fractions** — at the largest 2–3 sizes, `p_stage = t_stage / t_total`.
- **Amdahl ceiling** — `ceiling(p) = 1/(1 − p)` per stage, and for the top-2 stages jointly.
  Worked check: `p=0.15 → 1.18`.
- **Disease classifier** (thresholds are config defaults):
  - **B** if overall exponent `a ≳ 2.7` and large-system time is the pain → lower scaling.
  - **A** if single-point time is the pain, exponent modest, dominant stage is a
    well-optimized library stage (`jk`/`diag`) with low Amdahl ceiling for the *rest* →
    cheaper method / RI / COSX; report the ceiling to prove kernels are Amdahl-limited.
  - **C-hint** (usage, not measured): given `target_count` + measured single-point time,
    estimate total serial time; recommend multi-GPU throughput if it dominates. User supplies
    `target_count`.
- **Kernel-worthiness verdict** — per candidate stage: its `p`, Amdahl ceiling, whether a
  mature library already covers it (`jk`,`diag` → yes, avoid; `xc` grid → partial, low
  ceiling), and a one-line "worth it? / not worth it?" justified by the numeric ceiling.

### `report/`

- `results.csv` — one row per run (all `RunRecord` fields).
- `results.md` — headline **diagnosis + recommendation**, then: (a) scaling table per
  functional; (b) fitted exponents; (c) stage-fraction + Amdahl-ceiling table; (d) GPU-vs-CPU
  speedup.
- Plots (matplotlib): log-log time vs `N_bf` (total + per stage); stacked-fraction-vs-size.
- Per-run logs; pinned versions + GPU model in every record. Report generation is
  deterministic given fixed inputs.

### Data flow

`systems` → `mol` → `runner` emits `RunRecord` per config → `report.csv` persists →
`analyze` consumes the CSV (pure data, no PySCF) → `classifier` emits
`Diagnosis(disease, dominant_stage, p, ceiling, recommendation)` → `report.markdown` renders.

---

## Testing (pytest — CPU-only, no GPU)

**Unit**
- `alkane_formula`: `C_{2n}H_{4n+2}` correct; bond lengths sane; no overlaps.
- `water_cluster`: `m` molecules, non-overlapping, O–H ≈ 0.96 Å.
- `acene`: ring count / formula correct; planar; no overlaps.
- `scaling_fit`: synthetic `t=c·N³` → a≈3.0; `t=c·N` → a≈1.0.
- `amdahl`: `p=0.15→1.18`; `p=0.5→2.0`; `p→1→large`.
- `disease_classifier`: synthetic inputs → correct A/B/C-hint; boundary cases.
- `stage_fraction`: fractions sum to 1 within tol; `other` non-negative.
- `timing_parse`: canned GPU4PySCF/PySCF log text → expected `StageTimings`.

**Integration** (CPU PySCF, tiny — keep CI fast)
- End-to-end on the smallest 2–3 alkanes with plain PySCF (PBE, minimal/SVP): runner returns
  energies matching a stored reference within tol, stage timings populated, analyze + report
  produced with no GPU. GPU4PySCF path exercised manually on the GPU box, not in CI.

**Property**
- Energies monotone/consistent across a ladder; `N_bf` increases with size; report generation
  deterministic given fixed inputs.

---

## Dependencies & environment

`uv` project, Python 3.12. Runtime: `pyscf`, `numpy`, `scipy` (curve fit), `pyyaml`.
Optional: `matplotlib` (plots), `rdkit` (embedding). Real GPU runs: `gpu4pyscf-cuda12x`.
Tests/CI run CPU-only on PySCF. `nvidia-smi` output + all versions recorded per run.

---

## Milestones & acceptance

- **M1 systems + tests** — ladders + generator tests green. *Accept:* alkane/water/acene
  build; formula/geometry asserts pass.
- **M2 runner (CPU first)** — single-point + logger-parse timing behind the interface, CPU
  PySCF path. *Accept:* small alkanes run on CPU; `StageTimings` populated; energies match ref.
- **M3 GPU path** — GPU4PySCF backend + CPU-vs-GPU speedup. *Accept:* a ladder runs on the GPU
  box; per-stage GPU timings recorded. (Manual, not CI.)
- **M4 analyze** — scaling fits + stage fractions + Amdahl + classifier. *Accept:*
  synthetic-data tests pass; classifier returns A/B/C on real ladder outputs.
- **M5 report** — csv + md + plots with the headline diagnosis. *Accept:* `results.md` shows
  the scaling table, exponents, Amdahl ceilings, and a clear diagnosis + recommendation.

**Definition of done:** running the harness on a real target system (GPU box) produces
`results.md` stating (1) the fitted scaling exponent, (2) the dominant stage + its time
fraction, (3) the Amdahl ceiling for accelerating it, (4) a diagnosis (A/B/C) with a specific
recommendation — enough to decide *whether and where* any further acceleration (including a
custom kernel) is justified, with numbers behind it.

---

## Encoded principles (docs)

- Measure before optimizing; make the Amdahl ceiling explicit so low-value kernels are
  visibly low-value.
- Functional choice moves the bottleneck: pure GGA stresses `xc` grid eval; hybrids stress
  `jk`/exact exchange. Always report both.
- `N_bf`, not `N_atom`, drives cost — fit against basis-function count primarily.
- Don't fabricate stage splits: unattributable time goes to `other` and is labeled so.
- This harness only decides the direction. Follow-on work (linear-scaling sparse kernels for
  B, cheaper-method integration for A, multi-GPU throughput for C) each gets its own spec once
  the diagnosis is in.
