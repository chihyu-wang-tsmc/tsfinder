# The six stages, and how to swap one

This pipeline is six stages. Each has a defined input/output contract, so any stage can be replaced
independently and benchmarked against the shipped implementation. That is the intended way to
experiment: **swap one stage, hold the other five fixed, and let stage 5 be the judge.**

| # | stage | shipped implementation | swap by |
|---|---|---|---|
| 0 | **endpoints** | DFT: fragments embedded separately → relaxed to fmax 0.005 → assembled by atom map → binding-energy acceptance (−0.6, +0.05) eV | `tsfind endpoints --source <npz>` with your own `x_react`/`x_prod`/`e_react` |
| 1 | **candidate generation** | RitS (flow matching, 5 TS candidates per reaction); the restrained **drive is a second generator**, not a separate stage | `tsfind search --samples <multi-frame .xyz>` — any file of candidate geometries, from any method |
| 2 | **refinement** | eSEN (OMol25) surface: FD Hessian + Bofill mode-following, all candidates | `--surface esen\|uma\|aimnet2\|gfn2`, or add one class to `tsfind/surfaces.py` (the PES protocol: `energy(x)`, `gradient(x)`, Ha and Ha/Å) |
| 3 | **connectivity screen** | displace ±0.30 Å along the dominant mode, relax free to fmax 0.002, read the mapped-bond fingerprint on the **relaxed** landings | same `--surface` mechanism, or replace `tsfind.ensemble.screen_connectivity` |
| 4 | **ranking** | sort survivors by surface barrier | replace the sort; but read the caveat below |
| 5 | **certification** | DFT: 1–2 refine steps, analytic Hessian (`grid_response=True`) → `n_negative == 1`, IRC on relaxed landings, barrier vs both references | **do not swap this one** — it is the referee every swap is scored against |

## Is six the right number?

Yes — with three honest caveats from running this pipeline on four vendor reactions:

1. **Stage 4 is deliberately thin.** It is a sort. The measured reason it cannot be more: the best
   surface's ranking error (0.031–0.055 eV) is the same size as the conformer gaps that decide a
   champion (0.04–0.2 eV). The real decision therefore lives in stage 5's *error band* — every
   survivor within 0.08 eV of the leader gets certified, and the champion is the lowest **certified**
   connecting barrier. A better stage 4 (e.g. a re-rank at consistent geometries — measured to
   recover the champion where landing-ranking loses it) reduces how many geometries stage 5 pays
   for; it never decides the answer.
2. **The drive belongs inside stage 1, not beside the pipeline.** It consumes endpoints and emits a
   candidate — exactly the stage-1 contract. Framing it this way is what makes generator swaps
   clean: RitS, the drive, or your method are all "things that produce candidate geometries", and
   they are **pooled, never substituted**. Complementarity is measured in both directions: on the
   one batch-1 reaction whose drive fails out-of-span, RitS still delivered (a generator that
   consumes only connectivity does not inherit a surface's training span); on both large batch-2
   Si-N reactions RitS returned only junk (candidates 6-25 eV over the plausibility ceiling, or
   refinements that did not converge) and the drive seed was the sole survivor. A stage-1
   implementation that *replaces* the pool with its own output loses whichever reaction the other
   generator owned -- which is exactly the bug that cost reaction 6 a search cycle.
3. **Stages 2+3+4 share one surface evaluation budget** and run in one process (`tsfind search`),
   while 0 and 5 are DFT processes — torch and cupy cannot share a process. Six *conceptual* stages,
   three *executions*. Keep that grouping; splitting the middle three into separate processes would
   re-evaluate the surface for nothing.

## Rules a replacement must keep (each one bought with a real failure)

- **Stage 1 replacements:** more candidates is better than better candidates — the ensemble exists
  because single-conformer barriers ran 0.20–0.47 eV high. Emit *diverse conformers*, not one best
  guess. Add to the pool; do not replace it.
- **The drive's four-centre diagnostic is advisory, and it false-alarms on asynchronous
  mechanisms.** It flags a guess whose changing bonds are not all at intermediate length — the
  signature of a torn-apart geometry. But in an asynchronous four-centre reaction one pair genuinely
  leads: all three batch-2 reactions transfer a proton first and break Si-N later, so the breaking
  bond still sits at 1.00-1.02x its covalent length at a perfectly good top. Read the diagnostic as
  "look at the fingerprint", never as a filter — nothing downstream gates on it.
- **Stage 2 replacements:** the surface's dominant eigenvector is trustworthy; its eigenvalue
  *count* is not (measured index 4–12 where DFT says 1). Never gate on an NN Hessian index.
- **Stage 3 replacements must keep the resolvability guard**: if |λ₁| < 0.05 Ha/Å², the verdict is
  noise — mark the candidate `unresolved` and defer to a DFT IRC. This is the one failure mode
  stage 5's Hessian cannot catch (a non-connecting saddle is still a real saddle), so a screen
  without the guard ships wrong champions *silently*. Also: judge **relaxed** landings only; a
  threshold applied to a geometry still on a slope has already caused one wrong rejection.
- **Stage 4 replacements:** ranking is advisory. Do not let a swap turn it into a hard filter —
  stage 5 walks down the list until something certifies, precisely because the surface's leader once
  was a certified saddle that connected nothing.
- **Stage 5 is fixed.** Comparing generator A to generator B means: same endpoints, same stages 2–4,
  and the score is what stage 5 certifies (n_negative, connectivity, barrier, and DFT cost in SCF
  solves). `runs/<reaction>/result.json` records all of it.
- **The mode's direction is reported, not judged.** An index-1 saddle can be the saddle of something
  else: a methyl group on its rotational barrier has `n_negative == 1` too. Stages 3 and 5 therefore
  record which way each negative mode moves the mapped bonds (`direction` / `directions` in
  `result.json`) and warn when its `alignment` with "breaking bonds lengthen, forming bonds shorten"
  is below 0.25. It enters neither the screen, nor the walk down the ranking, nor the certificate;
  making it a gate would be a stage-5 change, so by consensus only. A replacement
  `screen_connectivity` may return it as a fifth value or leave it out. The numbers behind 0.25, and
  what the check cannot see: `results/2026-12-23-mode-direction-check.md`.

## How to run a swap experiment

```bash
# baseline
tsfind endpoints rxn4_ring6_open_33
tsfind search    rxn4_ring6_open_33                        # bundled RitS candidates
tsfind certify   rxn4_ring6_open_33
cp -r runs/rxn4_ring6_open_33 runs/baseline_rxn7

# your generator: emit candidates.xyz (multi-frame), then
tsfind search  rxn4_ring6_open_33 --samples candidates.xyz
tsfind certify rxn4_ring6_open_33
diff <(python -m tsfind.cli report runs/baseline_rxn7) <(python -m tsfind.cli report runs/rxn4_ring6_open_33)
```

Reference results to beat, per reaction, are in `GUIDE.md` §4 and
`deliverable/vendor-level-wb97x/expected_values.json` — the current standard,
wB97X-D3(BJ)/6-311+G(d,p). (`deliverable/gaussian-verification/` is the earlier B3LYP-D3(BJ)/
def2-TZVP package, kept as the record of what was delivered in August; its numbers are 0.29–0.47 eV
higher and are not a target.)
