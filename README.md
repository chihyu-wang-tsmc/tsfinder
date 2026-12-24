# tsfinder

**The base pipeline for certified transition-state search.** A learned potential does all the
exploring and claims nothing; a DFT Hessian decides what is true. On the reference reactions this is
**≈47× cheaper** than the all-DFT route at an unchanged acceptance standard — and the acceptance
standard is the point: a transition state here means `n_negative == 1` from an analytic Hessian plus
IRC connectivity, never a converged force.

This repository is **infrastructure**: six stages behind fixed contracts, each independently
swappable. Bring your own candidate generator, surface, or screen; hold the other stages fixed; let
stage 5 (DFT certification) be the judge. The bundled implementations are the measured baseline to
beat.

## The six stages

| # | stage | bundled implementation | swap by |
|---|---|---|---|
| 0 | endpoints | DFT fragment build + binding acceptance | `endpoints --source <npz>` |
| 1 | candidate generation | RitS samples (the restrained drive is a second generator) | `search --samples <xyz>` |
| 2 | refinement | eSEN (OMol25), FD Hessian + Bofill | `--surface`, or one class in `tsfind/surfaces.py` |
| 3 | connectivity screen | ±0.30 Å along the dominant mode, relaxed landings, resolvability guard | `--surface` / replace the function |
| 4 | ranking | sort by surface barrier (advisory) | replace the sort |
| 5 | certification | DFT refine + analytic Hessian + IRC + barrier | **fixed — the referee** |

Full contracts, the rules a replacement must keep, and a worked swap experiment:
**[docs/STAGES.md](docs/STAGES.md)**.

## Quickstart

```bash
uv run --extra dev --extra gpu --extra embed python -m tsfind.cli doctor   # what works here
uv run --extra dev --extra gpu --extra embed python -m tsfind.cli list     # bundled reactions & surfaces
python -m tsfind.cli verify my_geometry.xyz     # certify ANY geometry — no pipeline needed
python -m tsfind.cli run rxn4_ring6_open_33       # endpoints -> search -> certify, three processes
```

Expected result for that last command (reference level: wB97X-D3(BJ)/6-311+G(d,p), the
vendor-confirmed standard): champion `n_negative = 1`, barrier **+1.380 eV** vs the reactant
complex. Per-reaction reference results:
[docs/GUIDE.md](docs/GUIDE.md) §4 and `deliverable/gaussian-verification/expected_values.json`.

## Documentation

| read this | for |
|---|---|
| [docs/HANDOFF.md](docs/HANDOFF.md) | **start here**: what is certified, what is running, what to pick up next |
| [docs/GUIDE.md](docs/GUIDE.md) | using the pipeline: every command, costs, the failure modes and their mitigations |
| [docs/STAGES.md](docs/STAGES.md) | extending it: stage contracts and the rules swaps must keep |
| [CONTRIBUTING.md](CONTRIBUTING.md) | developing it: setup, tests, how to add a surface or generator |
| [docs/PROJECT-OVERVIEW.md](docs/PROJECT-OVERVIEW.md) | why it is built this way: every method tried, with measurements ([中文版](docs/PROJECT-OVERVIEW.zh-TW.md)) |
| [docs/VENDOR-RESULTS.zh-TW.md](docs/VENDOR-RESULTS.zh-TW.md) | the chemistry results on the four reference reactions |
| [docs/results/](docs/results/) | 25 dated result documents — every number above traces to one |
| [research/](research/) | frozen copies of the analysis scripts those documents cite |
| [deliverable/vendor-level-wb97x/](deliverable/vendor-level-wb97x/) | **current** certified geometries and expected values at the reference level |
| [deliverable/gaussian-verification/](deliverable/gaussian-verification/) | the August Gaussian cross-verification package — B3LYP-era, kept as the delivery record |
| [slurm/README.md](slurm/README.md) | running it on a SLURM cluster: job templates, dependencies, H200 notes |
| [docs/gpu-dft-diagnose.md](docs/gpu-dft-diagnose.md) | the DFT profiling harness the project began as (still ships as `gpu-dft-diagnose`) |

## Layout

```
tsfind/            the pipeline package (CLI: doctor/list/inspect/verify/endpoints/search/certify/run/report)
ts_finder/         DFT method layer (SCF, gradients, analytic Hessians, GPU backends)
atomistic_foundation/  saddle toolbox (FIRE, Bofill refiner, classifier) + ML training utilities
gpu_dft_diagnose/  the profiling harness
data/              mapped reaction SMILES, certified endpoints, TS candidate sets
models/            Meta's eSEN-sm-conserving (OMol25) checkpoint, under the FAIR Chemistry License
docs/results/data/ certified geometries (*.npz) — everything a shipped number rests on
tests/             pytest suite (269 tests; tsfind's subset needs no GPU)
runs/              per-reaction working directories (checkpoints, geometries, logs); _chain/ holds
                   the stdout of multi-stage chain runs
slurm/             SLURM job templates for running the three stages on a cluster
deliverable/       packages handed to the vendor (Gaussian cross-verification, vendor-level geometries)
```

## Two names

The repository is **tsfinder**; the Python package is **`tsfind`** (`python -m tsfind.cli`, or the
`tsfind` script after `uv sync`). Historical commits refer to the original private repo `tsml-tsmc`;
commit hashes cited in `docs/results/` resolve in this repository's history.
