# Design — the family-transfer experiment (the founding premise, finally tested)

**Question:** can one learned surface, trained on part of a reaction family, locate a held-out
member's TS cheaply enough that DFT is only needed for final refinement + certification?
This decides whether the project is a consultancy (DFT pipeline, half-day/reaction) or a product
(ML-amortised, minutes-to-hours/reaction).

## Family and holdout — chosen for honesty, not convenience

**Family: the four vendor condensations** (rxn 4/5/6/7). NOT the chlorosilane eliminations — three
of those four are parked on the silylene-plateau wall, so a transfer test there would confound
"ML failed to transfer" with "the family itself defeats our tools".

The vendor family is mechanistically coherent (silanol O attacks ring/chain Si; stepwise; 2/4 via
pentacoordinate Si), commercially the real target, and every member has a resolved reference answer.

**Holdout: rxn 7 (6-ring opening, 33 atoms).** Rationale:
- its verified TS (+1.617 eV, n_neg=1, h-stable, IRC'd) is the freshest, cleanest reference;
- training will contain its closest mechanistic analog (rxn 5, the 4-ring opening) *and* two
  non-analogs — so the test measures interpolation within a mechanism class, which is exactly the
  commercial claim ("we've seen your chemistry class before");
- it is the largest member: transfer must survive the size step 26/27/33 → 33.

## Data reality check (honest)

The benchmark checkpoints store **geometries + energies** for drive points, brackets and IRC
landings (~60–120 per reaction) but **no gradients** — those were computed in the thousands during
Hessians/FIRE and never persisted. Training needs forces.

**Data plan:** relabel stored path geometries + interpolants + small random displacements with one
energy+gradient solve each. Target ≈ 1200 points across rxn 4/5/6 (≈ 400/reaction, concentrated
near the paths' TS regions — the smoothed-ridge failure on SiHCl3 came from underweighting exactly
there). Cost ≈ 6–8 GPU-h (15–27 s/solve, MPS-concurrent). All labels persisted to
`.scratch/family/dataset.npz` AND rsynced into `docs/results/data/` if under 50 MB.

## Model

The repo's existing equivariant PES (`PESModel`, hs=16 was optimal at 173 examples on HCN; hs=32
was WORSE — capacity is not monotonic at small data). Elements H/C/O/Si/Cl. Open question we will
measure, not guess: capacity at 1200 examples × 33 atoms. Ladder hs ∈ {16, 32, 64}, pick by
held-out force-MSE within the training reactions (never by looking at rxn 7).

## Protocol (pre-registered, in order)

1. **Surface quality gate:** force-MSE on held-in validation < 0.1 (Ha/Å)² AND energy profile along
   rxn 5's stored drive path reproduces the +1.208 barrier within 0.3 eV. Fail → report "surface
   not learnable at this data size", stop. (No rxn-7 data touched yet.)
2. **Transfer probe (cheap, decisive):** evaluate the ML surface along rxn 7's *stored* drive path.
   If the ML profile's top is within 0.4 eV and 2 drive-points of the true top, the surface "sees"
   the held-out ridge. Fail → report transfer failure with the profile plot, stop.
3. **ML-driven search:** re-run the rxn-7 pipeline (drive → bracket → refine) ENTIRELY on the ML
   surface from the DFT endpoints. Cost target: minutes.
4. **DFT verification (the only DFT spent on the holdout):** take the ML saddle guess; refine +
   certify + IRC on DFT. **Success =** same TS (barrier within 0.15 eV of +1.617, matching
   geometry/connectivity) with **< 25% of the pure-DFT run's solve count** (rxn 7 took ≈ 6.4 h; the
   verification budget is ≈ 1.6 h). Partial success = same TS but weaker savings (report the actual
   ratio). Failure = ML guess refines to a different/no saddle (the SiHCl3 smoothed-ridge failure
   mode) — reported as such.

## Pre-registered risks

- **Smoothed ridge** (SiHCl3 precedent): mitigated by TS-region-weighted sampling; if it recurs at
  this data scale, that IS the result.
- **Capacity/data mismatch**: the hs ladder is chosen on held-in data only.
- **5-element embedding at 1200 points** may be data-starved; the L3 electronic features stay
  zeroed (closed-shell rule, grounded earlier).
- The holdout's pentacoordinate intermediate must emerge from rxn-5 analogy — if the surface
  hallucinates a concerted path (no intermediate), step 4's IRC will expose it.

## Cost budget

Relabeling 6–8 h + training ≈ 1 h + ML search ≈ minutes + DFT verification ≤ 2 h ≈ **one GPU-day**,
strictly less than one more DFT reaction. The comparison the report will lead with:
pure-DFT rxn 7 = 6.4 h vs (amortised data 8 h) + transfer marginal cost ≤ 2 h — i.e. the premise
"the surface pays for itself by the second new family member".
