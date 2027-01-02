# Handoff — state of the work, 2026-09-08

Where the project actually is, what is running, and what the next session should pick up. For *how
to use* the pipeline read `docs/GUIDE.md`; for *how to change* it read `docs/STAGES.md`. This file
is the "what is true right now" layer and goes stale on purpose — update it, do not append to it.

## The standard

One line decides every verdict in this repo:

```python
# tsfind/surfaces.py
REFERENCE_LEVEL = dict(functional="wb97x", basis="6-311+g(d,p)", disp="d3bj", df=True)
```

wB97X-D3(BJ)/6-311+G(d,p), the vendor's own level, confirmed 2026-08-25. It is the single source of
truth — `reference_label()` derives every printed and rendered mention from it, and
`tests/tsfind/test_reference_level.py` pins it. **Certificates do not transfer across levels**;
that is measured, not assumed (four B3LYP-certified objects failed re-certification here). Changing
that dict invalidates every number in the repo, so changing it means re-certifying, not editing
docs.

A transition state means `n_negative == 1` from an **analytic** Hessian plus an IRC that connects
reactant to product. A converged force is not a transition state. This rule is why four mechanisms
were retracted in July (`docs/results/2026-07-31-*.md`) and it is not negotiable. Two of the four came
back with their Hessians: `rxn4` and `rxn3` go through a five-coordinate intermediate
(`docs/results/2026-12-31-rxn4-goes-in-two-steps.md`,
`docs/results/2027-01-02-rxn3-goes-in-two-steps.md`).

## Reaction status

| reaction | atoms | status |
|---|---|---|
| `rxn1_acyclic_26` | 26 | certified, **+1.049 eV** vs separated reactants (+1.755 vs complex) |
| `rxn2_ring4_open_27` | 27 | certified, **+0.465 eV** (+1.156 vs complex) |
| `rxn3_ring6_elim_33` | 33 | certified, **−0.140 eV** (+0.621 vs complex; two steps, the first top is the higher one; corrected 2026-12-28 and 2027-01-02) |
| `rxn4_ring6_open_33` | 33 | certified, **+0.936 eV** (+1.543 vs complex; two steps, s0 is the higher top) |
| `rxn5_ring6_sin_84` | 84 | **certification in flight** (see below) |
| `rxn6_cage_sin_75` | 75 | **certification queued** (see below) |
| `rxn7_dehydro_54` | 54 | certified, **+5.99 eV** vs separated (+6.24 vs complex) |

The four batch-1 barriers are relaxed to fmax 0.0005 Ha/Å since 2026-12-30, ten times tighter than the
pipeline's own stop (`docs/results/2026-12-30-four-champions-at-one-tolerance.md`). Numbers and
geometries: `deliverable/vendor-level-wb97x/expected_values.json`. The vendor
re-verified 3/4 independently; the fourth (`rxn3`) is the instructive one. Until 2026-12-28 this file
named s4 and said that the lower saddle s0 connects nothing. s0 does connect: the 08-31 check had read
its landings while they were still on a slope. Relaxed to the end it reaches reactant and product and
lies 0.361 eV below s4 (`docs/results/2026-12-28-rxn3-s0-is-the-transition-state.md`). Connectivity still
decides, but only on landings that have landed: 0.002 Ha/Å was tight enough here, 0.006 was not. s0 was
not the end of it either. A wider search with 45 more guesses per reaction found a way in two steps whose
highest point lies 0.047 eV below s0 (`docs/results/2027-01-02-rxn3-goes-in-two-steps.md`), and nothing
lower for the other three. The coordinates of that transition state could not be copied off the machine
that computed them, so the geometry in `deliverable/` is still s0.

`rxn7_dehydro_54`'s barrier is high enough that the thermal path is quantitatively infeasible — the
finding is real and is a catalysis question, not a search failure
(`docs/results/2026-09-07-rxn7-dehydro-first-batch2-certification.md`).

## In flight on the workstation (does NOT follow you to the cluster)

Two jobs are running on the local RTX PRO 6000 box as of this writing:

- `rxn5_ring6_sin_84` — `certify`, PID 161303, started 2026-09-07 15:14, >11 h in, ~61 GB on the
  card. Log: `runs/rxn5_ring6_sin_84/run.log`, chain stdout `runs/_chain/rxn5_ring6_sin_84.log`.
- `rxn6_cage_sin_75` — a watcher (`sh` loop) waits for PID 161303 to exit and then starts `certify`,
  appending to `runs/_chain/rxn6_certify3.log`. Its first attempt died of GPU OOM after 2.5 h
  because both certifications were on one card; that is why it is serialised now.

If you are reading this on the H200 cluster, **these results are on the other machine.** Either
copy `runs/rxn5_ring6_sin_84/` and `runs/rxn6_cage_sin_75/` across (the checkpoints make certify
resumable per candidate) or resubmit both there:
`./slurm/submit_chain.sh rxn5_ring6_sin_84 rxn6_cage_sin_75`. Do not start a third certification
next to the two local ones.

Both reactions reached certification the same way, and it is worth knowing before reading their
logs: **RitS returned only junk on both** (candidates 6–25 eV over the plausibility ceiling, or
refinements that did not converge), and the restrained drive's seed was the sole survivor. Both
seeds are asynchronous four-centre tops — the proton transfers first, Si–N breaks later — so the
drive's four-centre diagnostic prints `FAIL` on a perfectly good geometry. It is advisory; nothing
gates on it.

## Moving to H200 / SLURM

`slurm/` has the templates and `slurm/README.md` the three things that will bite you. The short
version:

1. `cp slurm/site.env.example slurm/site.env`, fill in partition/gres/scratch/modules.
2. On an interactive compute node, run `tsfind doctor` **before** queueing anything long. The
   gpu4pyscf/cupy stack is expected to work on sm_90 but has not been measured there.
3. One certification per GPU, always. `submit_chain.sh` enforces it with `afterany`.
4. Scratch must be node-local (`$SLURM_TMPDIR`), never a parallel filesystem.
5. The cost hints in `tsfind/cli.py` (`SECONDS_PER_GRADIENT`, `SECONDS_PER_ANALYTIC_HESSIAN`) are
   Blackwell measurements. Re-measure and update, or read them as order-of-magnitude.

## Known gaps, in the order worth fixing

1. **The finite-difference Hessian is not checkpointed.** `_fd_hessian` issues 2·3n independent
   gradients — 450 of them on 75 atoms, hours of DFT — and a job killed in the middle repeats all of
   them. The gradients are already independent (there is a `gradient_map` hook for concurrency), so
   caching them by displacement index into the run checkpoint is a contained change. This is the
   single biggest robustness win under a cluster walltime cap.
2. **`rxn7_dehydro_54` has one soft spectator mode left.** The certified geometry's settled mode is
   −0.0007 Ha/Å² (≈ −47i cm⁻¹, 99.7 % of the motion on a spectator NEt group). Our verdict is
   `n_negative == 1`; another code's frequency printout may well count two imaginary. One more
   settling cycle (`research/study/p17b_rotor.py` is the protocol) before that geometry goes
   vendor-facing.
3. **Stage 4 could pay for fewer certifications.** Re-ranking at consistent geometries was measured
   to recover the champion where landing-ranking loses it. It never decides the answer — it decides
   how many geometries stage 5 pays for.
4. **Batch-2 deliverables are not written.** Once rxn5 and rxn6 certify, extend
   `deliverable/vendor-level-wb97x/` and `docs/VENDOR-RESULTS.zh-TW.md`, and write the dated result
   document.

## Two housekeeping items the user asked to be reminded of

- The **vLLM server** on the workstation (was PID 2763847) was stopped to free the GPU and has not
  been restarted. Only the user can restart it.
- A **HuggingFace token** was pasted into a chat transcript on 2026-08-07 and should be revoked at
  https://huggingface.co/settings/tokens. The gated repos it reaches (`facebook/OMol25`,
  `facebook/UMA`) are needed by the `esen`/`uma` surfaces, so issue a replacement and keep it in the
  environment, never in a file.
