# Contributing

This repo is the joint project's **base pipeline**. The intended contribution is a stage-swap
experiment: replace one of the six stages, hold the other five fixed, and report what stage 5
certifies. Read `docs/STAGES.md` first — it defines the contracts and the rules a replacement must
keep, each of which was bought with a real failure.

## Setup

```bash
uv sync --extra dev --extra gpu --extra embed     # from the repo root, always via uv
uv run --extra dev --extra gpu --extra embed python -m tsfind.cli doctor
```

`doctor` tells you what works and what each missing piece blocks. Notable externals: the OMol25
surfaces (`esen`, `uma`) need `--with fairchem-core`, and `uma` also needs HuggingFace access to the
gated `facebook/UMA` (`esen` loads from `models/`); GFN2-xTB needs `--with tblite`.

**Scratch space:** this machine's /tmp is a small tmpfs that other workloads fill; a full /tmp
kills PySCF mid-run (it writes integral scratch there by default). Export
`TMPDIR=$REPO/.scratch/tmp PYSCF_TMPDIR=$REPO/.scratch/tmp` for anything long-running.

**One certification at a time.** A DFT Hessian on a 75-84 atom molecule at the reference level
holds ~60 GB of GPU memory for hours. Two of them on one card is not slow, it is fatal: the second
allocation raises `cudaErrorMemoryAllocation` and kills a run that has already spent hours, with the
traceback landing in the chain's stdout rather than `runs/<reaction>/run.log`. Serialise the
certify stage across reactions (search stages are cheap and may overlap).

Two environment traps `doctor` also reminds you of: **torch and cupy must not share a process**
(the pipeline's three-process split exists because of this — keep it), and a stale CUDA MPS server
makes cupy fail with `cudaErrorDevicesUnavailable` (`echo quit | nvidia-cuda-mps-control`).

## Tests

```bash
uv run --extra dev --extra gpu --extra embed python -m pytest tests/tsfind -q   # fast, no GPU needed
uv run --extra dev --extra gpu --extra embed python -m pytest -q -m "not slow"  # full suite, ~10 min
```

`tests/tsfind/` pins the things that silently break results if regressed: the bond-change derivation
against all four production runs, the drive-policy rule, the connectivity criterion (including the
saddle-that-connects-nothing trap), permutation-invariant RMSD, and the certification error band.
**If your change touches any of those, add the pinning test with it.**

## Adding a surface

One class in `tsfind/surfaces.py` implementing the PES protocol — `energy(x)` and `gradient(x)`,
coordinates in Å, energy in Hartree, gradient in Ha/Å — plus an `INFO` entry. Use the one-geometry
cache mixin; the drive and refiner ask for energy and gradient at the same point. Then measure it
before trusting it: the label-free probe (a surface's force at a certified stationary point IS its
error, since the true force there is zero) and the conformer-ranking check both live in
`research/study/p10_rank_probe.py` and need no new labels.

## Adding a candidate generator

No code needed: emit a multi-frame XYZ and pass `tsfind search --samples yours.xyz`. Emit **diverse
conformers**, not one best guess — single-conformer barriers ran 0.20–0.47 eV high on this family.
To bundle a generator's output for a known reaction, drop the file at `data/ts_samples/<reaction>.xyz`.

## Adding a reaction

Add a mapped SMILES entry to `data/vendor_reactions/vendor_reactions.json` (every atom mapped, 1..N,
explicit H). Everything else — breaking/forming bonds, the drive coordinate, screen distances — is
derived. Check the derivation with `tsfind inspect <name>` before running anything.

## Ground rules

1. **Stage 5 does not change** except by consensus. Every experiment is scored against it.
2. **No claim without a Hessian.** `n_negative == 1` is the definition of a transition state,
   `== 0` of a minimum. A converged force is neither.
3. **Never gate on a learned surface's Hessian index** (measured: 4–12 negative modes where DFT
   says 1). The dominant eigenvector is fine; the count is not.
4. **Keep the resolvability guard** (`min_mode` in `tsfind/ensemble.py`): a screen verdict from a
   mode softer than 0.05 Ha/Å² is noise, and this failure is the one stage 5 cannot catch cheaply.
5. **Archive what a number rests on.** Reference geometries, IRC landings, endpoints — if a claim
   divides by it or depends on it, it goes in the run directory or `docs/results/data/`, not a
   scratch tree.
6. **Report negatives.** Half the value of `docs/results/` is the methods that measurably failed
   and why. A swap that loses to the baseline is a result; write it down.

## Results and PRs

A swap experiment PR should contain: the code (or the sample file), the run directories'
`result.json` for baseline and swap on at least one bundled reaction, and a short dated note under
`docs/results/` in the existing style — claim, numbers, and what would falsify it.
