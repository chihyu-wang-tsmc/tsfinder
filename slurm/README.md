# Running on a SLURM cluster

The pipeline is three processes by design (torch and cupy cannot share one), which maps onto SLURM
without changes: **one stage, one job, one GPU.**

```bash
cp slurm/site.env.example slurm/site.env     # edit: partition, gres, walltime, scratch, modules
./slurm/submit_chain.sh rxn5_ring6_sin_84 rxn6_cage_sin_75
squeue -u "$USER" -o '%.10i %.28j %.10M %.20E'
```

`submit_chain.sh` submits `endpoints -> search -> certify` per reaction with `afterok` between
stages, and serialises the **certify** stages across reactions with `afterany`. Everything
cluster-specific lives in `slurm/site.env` (gitignored); the two scripts hold no site values.

To resume one stage — the normal move after a walltime kill, since checkpoints are on disk:

```bash
STAGES=certify ./slurm/submit_chain.sh rxn6_cage_sin_75
```

## Three things that will bite you

**1. One certification per GPU.** A reference-level Hessian on a 75–84 atom molecule holds ~60 GB
of GPU memory for hours. Two on one card is not slow, it is fatal: the second allocation raises
`cudaErrorMemoryAllocation` and kills a job that has already spent hours. This cost a 2.5-hour
rxn6 certification on 2026-09-07. `--gres=gpu:1` per job plus the `afterany` chain is the fix; do
not "helpfully" pack two certifications onto one card because the card looks big enough. Search
stages are cheap and may overlap freely.

**2. Scratch must be node-local.** PySCF writes integral scratch to `TMPDIR`. On a parallel
filesystem (Lustre/GPFS/NFS) that turns every DF-DFT gradient into an I/O benchmark, and on a
shared `/tmp` that another job fills, the run simply dies. `TSFIND_SCRATCH` in `site.env` defaults
to `$SLURM_TMPDIR`; check what your site actually provides (`/scratch/$SLURM_JOB_ID`,
`/local/$USER`, …) before the first long job, not after.

**3. Certification is not restartable mid-Hessian.** Checkpointing is per *candidate* — a refined
geometry and each IRC direction are saved as they complete (`runs/<reaction>/checkpoint.npz`), so a
resubmitted `certify` skips what finished. It is **not** per Hessian column: a job killed during
the Hessian repeats that whole Hessian, which on 84 atoms is the multi-hour part. Ask for generous
walltime rather than planning to resume. (If your site caps walltime below what an 84-atom
certification needs, the fix is to checkpoint `_fd_hessian`'s displaced gradients — see
"Known gaps" in `docs/HANDOFF.md`.)

## H200 notes

Development happened on one RTX PRO 6000 Blackwell (97 GB, sm_120). Moving to H200 (141 GB HBM3e,
sm_90 Hopper):

- **Verify the stack before queueing a long job**: `uv run --extra dev --extra gpu python -m
  tsfind.cli doctor` on a *compute node*, in an interactive allocation. `gpu4pyscf-cuda12x` and
  `cupy-cuda12x` ship sm_90 kernels, so this is expected to work — but it is expected, not
  measured, and `doctor` answers it in under a minute.
- **The published timings do not transfer.** `SECONDS_PER_GRADIENT` / `SECONDS_PER_ANALYTIC_HESSIAN`
  in `tsfind/cli.py` are Blackwell measurements used only for the `inspect` cost hint. Re-measure on
  H200 (one `certify` run's log gives you both) and update them, or read the hint as an order of
  magnitude.
- **More memory does not repeal rule 1.** 141 GB fits two 60 GB certifications on paper; the peak is
  spiky and the failure is a dead multi-hour job. Keep them serialised.
- **CUDA MPS** is what makes the concurrent-gradient path (`ts_finder.method.parallel`, measured
  2.2× at 4 workers) work. Most clusters do not enable MPS by default and some forbid it; without
  it, keep the sequential path. A stale MPS server shows up as `cudaErrorDevicesUnavailable`.
