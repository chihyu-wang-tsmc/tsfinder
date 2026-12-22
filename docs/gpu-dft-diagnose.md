# gpu-dft-diagnose — the DFT profiling harness the pipeline started from

A **measure-first** profiling & scaling harness for GPU4PySCF DFT. It does **not**
accelerate DFT — it **diagnoses** *why* a DFT workload is slow, so effort goes to the
right place before anyone writes a custom kernel.

## Why: three diseases, mutually exclusive cures

Slow DFT has (at least) three distinct root causes, and picking the wrong cure wastes
real engineering time:

- **Disease A — single-point is slow.** One calculation takes too long on its own.
  Cure: a cheaper method / RI / COSX. Custom kernels here are Amdahl-limited — even a
  perfect kernel on a 20%-of-runtime stage caps the speedup at 1.25x — so they're
  usually not worth it.
- **Disease B — N³ blow-up (poor scaling).** Runtime grows too fast with system size
  (fitted exponent above threshold). Cure: lower the *scaling* — linear-scaling DFT.
  Sparse/custom kernels are only justified here, and only if the system is gapped
  (acenes get harder to sparsify as the HOMO-LUMO gap closes with length).
- **Disease C — too many calculations.** The single-point cost is fine but you need
  thousands of them (e.g. a reaction-network screen). Cure: throughput via multi-GPU,
  embarrassingly-parallel dispatch. Kernels don't help at all here.

**Hard rule:** no custom kernel gets written until this harness's report shows a stage
with **both** (a) a large time fraction `p` **and** (b) poor coverage by existing
libraries (J/K build and the diagonalizer are already well covered by mature libraries
— XC grid evaluation is only partially covered). Everything downstream — actually
writing a kernel, or a linear-scaling rewrite, or a multi-GPU dispatcher — is gated on
this report and gets its own separate spec once the diagnosis is in.

This project explicitly does **not** write or optimize any kernel, and does not do
accuracy benchmarking (energies are only checked for sanity/consistency).

## Install

```bash
uv sync
```

Base dependencies (`pyscf`, `numpy`, `scipy`, `pyyaml`) are enough to run everything
on CPU, including the full test suite. Optional extras:

```bash
uv sync --extra gpu     # real GPU runs via gpu4pyscf
uv sync --extra plots   # matplotlib scaling/stack-plot PNGs in report output
uv sync --extra embed   # rdkit (reserved for a future geometry refiner — see Notes)
uv sync --extra dev     # pytest
```

Extras compose, e.g. `uv sync --extra gpu --extra plots --extra dev`.

## CPU quickstart (no GPU needed)

```bash
uv run gpu-dft-diagnose run --config configs/ci_smoke.yaml --out out
uv run gpu-dft-diagnose report --csv out/results.csv --out out
```

Then read `out/results.md` — the `## Diagnosis` section at the top is the headline:
disease (A/B/C), fitted scaling exponent, dominant stage + its Amdahl ceiling, and a
kernel-worthiness verdict. `out/results.csv` has the raw per-run rows (one row per
ladder size × functional × basis × df setting), and if the `plots` extra is installed,
`out/plots/scaling.png` + `out/plots/stack.png` are written too (the report command
import-guards matplotlib, so it's silently skipped without the extra).

`configs/ci_smoke.yaml` is intentionally tiny (alkanes n=1..3, PBE, sto-3g, no DF) so
the quickstart runs in well under a minute — it's meant to prove the pipeline works
end-to-end, not to produce a real diagnosis. Verified on this machine: 3 runs, `N_bf`
16/30/44, total wall time 6.4s/8.7s/13.3s, producing:

```
## Diagnosis

- **Disease A** — Disease A (single-point slow, exponent 0.70): use a CHEAPER method / RI / COSX. Dominant stage 'xc' has Amdahl ceiling 10.03x — custom kernels are Amdahl-limited here.
- Fitted total-time exponent (`pbe`): **0.70** (R²=0.951)
- Dominant stage: **xc** (fraction 0.90), Amdahl ceiling **10.03×**
- Kernel verdict: xc: p=0.90, Amdahl ceiling 10.03x. Grid XC eval is only partially library-covered; a kernel is possible but the ceiling is low — likely not worth it.
```

(This is a real diagnosis for a toy 3-point matrix — treat the specific numbers as a
pipeline smoke test, not a scientific conclusion; `configs/default.yaml` below is the
matrix sized to actually answer the question.)

There's also `analyze`, which just prints the headline without writing files or plots:

```bash
uv run gpu-dft-diagnose analyze --csv out/results.csv
```

## Real GPU run

```bash
uv sync --extra gpu
uv run gpu-dft-diagnose run --config configs/default.yaml --out out
uv run gpu-dft-diagnose report --csv out/results.csv --out out
nvidia-smi   # capture alongside the report — GPU model + driver are also stamped into each CSV row
```

`configs/default.yaml` runs the full matrix: PBE + B3LYP, on alkanes n=1..10, waters
m=1..20, and acenes r=1..5 at def2-svp, plus a def2-tzvp spot-check on the smaller half
of each ladder, with density fitting on/off (df only varies for the hybrid — DF is a
non-issue for pure GGAs since there's no exact exchange to approximate). Every CSV row
also stamps `engine_version` (`gpu4pyscf-<version>`), `pyscf_version`, and `gpu_model`,
so a results file is self-describing about what produced it. If both a `cpu` run and a
`gpu` run share `(label, functional, basis)` keys in the same CSV, `report` adds a
"GPU-vs-CPU speedup" table automatically.

### Blackwell / CUDA-13 caveat

This harness has been validated end-to-end on an **NVIDIA RTX PRO 6000 Blackwell
Server Edition** (driver reporting CUDA 13.0) with `gpu4pyscf-cuda12x` 1.7.4 and
`pyscf` 2.13.1 — the CUDA-12 gpu4pyscf wheel runs fine under the CUDA-13 driver
(sm_120 is supported by the CUDA 12.9 runtime libraries it pulls in).

The one real snag: this machine has **no system CUDA toolkit** installed (no `nvcc`,
no `/usr/local/cuda*`). `gpu4pyscf-cuda12x`'s own dependency metadata only requires
plain `cupy-cuda12x`, which — absent a system toolkit — cannot locate its CUDA runtime
shared libraries (`libnvJitLink.so` and friends) at import time, failing with
`DynamicLibNotFoundError`. This is a packaging gap, not a Blackwell/CUDA-13
incompatibility. The fix, already applied in this repo's `gpu` extra, is to pin
`cupy-cuda12x[ctk]` (its own `[ctk]` extra pulls the pip-distributed
`nvidia-*-cu12` runtime packages), so `uv sync --extra gpu` is self-sufficient on a
fresh box with no system CUDA toolkit. If you hit `libnvJitLink.so: No such file` on
a different machine, this is the mechanism to check first.

## Reading `results.md`

The `## Diagnosis` block at the top is the headline and is what most people should
read: it picks the largest system in the largest-`N_bf` functional group, fits the
scaling exponent, and reports the dominant stage / Amdahl ceiling / kernel verdict —
i.e. the actual A/B/C call.

Below that, `## Scaling — <functional>` sections (one per functional in the matrix)
give the full per-size table (`N_bf`, total wall time, all five stage times, SCF
iteration count) plus the fitted exponent and a stage-fraction/Amdahl table at the
largest size for that functional. Comparing functionals side by side is the point —
see the honest-stage-timing note below for why PBE and a hybrid can look very
different.

If the CSV mixes `cpu` and `gpu` engine rows for matching systems, a
`## GPU-vs-CPU speedup` table follows. If `report` was invoked with `--target-count`,
a `## Disease-C hint (throughput)` section estimates serial vs. multi-GPU wall time
for running that many single-points — useful for sizing a Disease-C throughput
argument without actually dispatching the full campaign.

## Honest stage timing (and its limits)

Stage timing is done by parsing PySCF's/GPU4PySCF's own `verbose=5` logger lines —
never by injecting instrumentation into the SCF loop — so it can't lie about where
time went, but it also can't attribute what the log doesn't split out. Any wall time
that can't be matched to a known stage line goes into `other`, always, by design; it
is never guessed or fabricated.

Concretely, at `verbose=5`:
- **gpu4pyscf** emits a combined `veff` line (J + K + XC together) and a separate
  `vxc` line (XC only). The harness computes `jk = veff − vxc` and `xc = vxc`. The
  diagonalization and density-fitting build steps aren't separately timed at this
  verbosity, so they honestly fall into `other`.
- **CPU pyscf** only separates out `xc`; nearly everything else — including J/K — is
  bundled into `other`, since CPU pyscf's own logging doesn't split J/K out the way
  gpu4pyscf's does.

This means `other` is often the largest bucket, especially on CPU — that's the
parser telling you the truth about what it could and couldn't attribute, not a bug.

Real numbers measured on this machine (real GPU run, C4H10 / def2-svp) show exactly
why functional choice matters: with **PBE** (pure GGA, no exact exchange), `jk ≈ 30%`
of wall time, `xc ≈ 18%`, `other ≈ 52%`. Switch to **B3LYP** (a hybrid, 20% exact
exchange) on the same system and `jk` jumps to `≈ 81%` while `xc` drops to `≈ 8%` —
the exact-exchange term in the J/K build becomes the dominant cost. This is exactly
the "functional choice moves the bottleneck" principle below, demonstrated with real
data rather than asserted — it's also why the default config always runs both a pure
GGA and a hybrid rather than just one.

## Principles this harness encodes

- **Measure before optimizing.** The Amdahl ceiling for the dominant stage is always
  reported explicitly, so a low-value kernel target is visibly low-value before
  anyone starts writing code.
- **Functional choice moves the bottleneck.** A pure GGA stresses the XC grid
  evaluation; a hybrid stresses J/K (exact exchange). Always run and report both —
  see the real PBE-vs-B3LYP numbers above.
- **Fit against `N_bf` (basis functions), not `N_atom`.** Cost scales with basis size,
  not atom count, so that's what the scaling exponent is fit against.
- **Don't fabricate stage splits.** Time the parser can't attribute to a specific
  stage from the actual log lines goes to `other` and is labeled as such — never
  guessed.
- **This harness only decides the direction.** It produces a diagnosis (A/B/C) and a
  kernel-worthiness verdict, not an implementation. Follow-on work — linear-scaling
  DFT for B, cheaper-method/RI/COSX integration for A, a multi-GPU dispatcher for C —
  gets its own spec once the diagnosis is in.

## Testing

```bash
uv run pytest -k "not gpu"
```

Runs CPU-only: **66 passed** (4 deselected — these are the tests whose *names*
merely contain "gpu", including the real GPU backend test, which auto-skips via
`pytest.importorskip("gpu4pyscf")` when the `gpu` extra isn't installed, so the
CPU subset is fully green with just the base `uv sync`). Add `--extra dev` if
you haven't already (`uv sync --extra dev`) to get `pytest` itself.

With `--extra gpu` installed (a CUDA box), the real GPU backend test also runs
(it takes noticeably longer — an actual DFT single-point on the GPU), and the
unfiltered `uv run pytest` is **70 passed**. If a long-running GPU job is
already active on the machine, prefer `-k "not gpu"` to avoid contending for
the device.

### Known limitation: acene geometry validated up to r=5

The linear-acene ladder generator (`gpu_dft_diagnose/systems/ladders.py::acene`) is
tested for correct formula and no atom overlap up to `r=4` rings, and has been
spot-checked by hand up to `r=5`; the minimum interatomic distance stays comfortably
above 0.9 Å (the bond-length sanity floor used throughout this codebase) through at
least `r=7`. Geometries beyond that haven't been checked — verify
`min_pairwise_distance` yourself before trusting a diagnosis built on a much longer
acene.
