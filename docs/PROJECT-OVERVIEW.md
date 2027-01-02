# Certified transition states for vendor-scale organosilicon chemistry — project overview

**Repository:** `NYCU-TSMC-JDP-2026/tsfinder` (formerly the private `tsml-tsmc`) · **Period:** 2026-07-06 → 2026-08-17 · **Hardware:** one
RTX PRO 6000 Blackwell · **Reference level:** B3LYP-D3(BJ)/def2-TZVP/RI on GPU (vendor-specified),
gas phase, closed shell.

> **Read the period line.** This document narrates the project through 2026-08-17 and quotes
> barriers at the level in force then. On 2026-08-25 the vendor confirmed their own level and the
> acceptance standard became **wB97X-D3(BJ)/6-311+G(d,p)**; everything was re-certified there and
> all four batch-1 barriers moved down by 0.29–0.47 eV. For the current numbers see
> `docs/HANDOFF.md`, `deliverable/vendor-level-wb97x/expected_values.json`, or the Chinese
> operational overview `PROJECT-OVERVIEW.zh-TW.md`. The methodology, measurements and reasoning
> below are unaffected — a level change moves the numbers, not the argument. Three verdicts did change:
>
> - On 2026-12-28 reaction 6's champion went from s4 to **s0**, because s0 connects after all
>   (`docs/results/2026-12-28-rxn3-s0-is-the-transition-state.md`). Below, "a lower saddle that connects
>   nothing" is that saddle, and the screen that rejected it was wrong.
> - On 2026-12-31 reaction 7 turned out to go in **two steps**, through a five-coordinate intermediate
>   that is a certified minimum (`docs/results/2026-12-31-rxn4-goes-in-two-steps.md`). Its champion and
>   its barrier do not change.
> - On 2027-01-02 reaction 6 turned out to go in **two steps** as well, on a way whose highest point lies
>   0.047 eV below s0 (`docs/results/2027-01-02-rxn3-goes-in-two-steps.md`). Below, "all four are
>   concerted" holds for reactions 4 and 5 only.

This is the whole project in one document: why it exists, what was tried, what each thing cost, what
survived, and what is still open. Every number traces to a dated result document in `docs/results/`;
the index is at the end.

---

## 1. The problem, and why it is not the obvious one

A semiconductor vendor needs **transition-state (TS) barriers** for gas-phase organosilicon
condensations — 26–33-atom reactions such as a trimethylsilanol reacting with a chlorocarbosilane to
form an Si–O–Si linkage. Barriers set rates; rates set process windows. The conventional route is
DFT saddle-point search, which for these systems costs hours to days per reaction and, more
importantly, is *easy to get wrong in ways that do not announce themselves*.

The project started as an ML question — *can a learned potential make this cheap?* — and the honest
answer arrived in two halves:

- **The expensive part was never the search. It was knowing when to believe a result.** Four of four
  reaction intermediates in the first delivered report failed when they were given a Hessian.
  That discovery cost more than every ML experiment combined and reshaped the whole project.
- **Once acceptance is disciplined, the search genuinely does become cheap** — currently ≈47× on an
  in-span reaction — and, as of the last week, most of that cheapness comes from foundation models
  we did not train.

The deliverable is therefore **a certified pipeline**, not a model: a sequence of stages in which a
learned surface does all exploration and claims nothing, and DFT Hessian certification is the sole
arbiter of every shipped number.

---

## 2. The story, in seven phases

### Phase 1 — Tooling and the first TSs (2026-07-06 → 07-18)

Built the saddle toolbox from scratch: `fire_minimize`, a CI-NEB, ML and DFT PES adapters,
`classify_stationary_point` (projected Hessian → number of negative eigenvalues), and
`refine_saddle` (eigenvector-following / partitioned-Newton) with Bofill Hessian updates.

Two TSs verified: HCN→HNC (a 3-atom demo, via ML+CI-NEB) and **SiHCl₃ → SiCl₂ + HCl**, the first
silicon-family TS, found by the refiner in 4 steps from a linear-path top.

**The rule that came out of it, and never left:** *no TS claim without the classifier.* It caught
three or more false positives in its first weeks.

### Phase 2 — Vendor scale, and the process knowledge that actually amortises (07-20 → 07-24)

Reaction 4 (26 atoms) was the first vendor-scale TS: fragment-assembly endpoints → bracketed
restrained drive → refiner → rotor enumeration → certification. It cost ~12 GPU-h and four wrong
diagnoses. Reactions 5, 6 and 7 followed at ~7.7, ~16.9 and ~15 GPU-h.

What amortised across reactions was **process knowledge, not ML**:

- Endpoints for bimolecular systems must be built by *fragment relaxation + mapped rigid-body
  placement*, never by embedding a multi-fragment SMILES (the fragments relax into each other), and
  the convergence tolerance must be tighter than the residual of its own input (0.005, not 0.03 —
  otherwise the "binding energy" is placement noise).
- The drive coordinate must be **one that no non-reactive shortcut can satisfy**. This is not "always
  drive the breaking bonds": reaction 4 needed the breaking bonds restrained (its shortcut was
  compressing the two molecules together); reaction 5 needed them *free* (its shortcut was tearing
  the ring open without the silanol participating).
- A free diagnostic exists before any refinement: at a true four-centre TS guess, **all four mapped
  bonds are at intermediate values**. If a breaking bond still sits at equilibrium length, the guess
  is bad.

The 8-reaction benchmark closed 07-24: four vendor reactions resolved; four in-house chlorosilane
eliminations, of which **three parked on the same wall** — 1,1-eliminations have near-zero reverse
barriers, so the TS is a razor ridge on a flat plateau. **Selection rule learned: the reverse
barrier, not system size, predicts difficulty.** The 26–33-atom vendor condensations (reverse
barriers 1.6–3.5 eV) were all *easier* than the 5–8-atom eliminations.

### Phase 3 — The conformer audit: barriers were systematically too high (07-26 → 07-28)

Evaluating **RitS** (an external flow-matching TS generator) against our certified TSs revealed
something bigger than the tool: refining all five RitS samples for reaction 4 produced a **TS
conformer ensemble spanning +1.545 to +1.857 eV**, and our published saddle at +2.015 eV lay *above
every one of them*.

**Single-conformer TS search — standard practice — overestimated barriers by 0.20–0.47 eV across the
family.** At process temperatures that is orders of magnitude in rate.

**Standing rule since:** a barrier claim requires a **saddle-side conformer ensemble** (generate →
refine all → certify all → IRC the champion). Single-conformer numbers are upper bounds and must be
labelled as such.

### Phase 4 — The certification audit: four mechanisms retracted (07-30 → 07-31)

Two things landed together.

**First, certification got 5× cheaper.** On 2026-07-21 we had reported the GPU DFT package's
analytic Hessian as broken (16 spurious negative modes at 26 atoms) and filed an upstream issue.
That was **our error**: `Hessian.grid_response` defaults to `False`, and with a fixed integration
grid the DFT energy is not translation-invariant, so second derivatives cannot annihilate the
translation vectors. With it on, the sum rule holds to 3.5e-7 and certification drops from 966 s to
**194 s** at 26 atoms — with no step-size ambiguity at all. The issue was publicly corrected and
closed. *Cost of the wrong diagnosis: nine days and a 5× speedup.*

**Second, that cheap certification was turned on the delivered report, and it failed.** Every
intermediate underpinning the published mechanisms had been accepted on a converged force alone:

| intermediate | `n_negative` | free relaxation at `fmax_tol = 0.0015` |
|---|---|---|
| rxn 6, O–Si adduct | **1** | slides 3.59 Å, releases 1.01 eV → reactant side |
| rxn 5, pentacoordinate Si | **2** | slides 5.38 Å, releases 1.14 eV → the reactant complex |
| rxn 7, pentacoordinate Si | **2** | slides 3.32 Å, releases 0.84 eV → reactant side |
| rxn 4, contact pair | **3** | slides 2.19 Å, releases 0.52 eV → **below its own zero** |

**Four of four. The headline "all four reactions are stepwise via a pentacoordinate silicate" was
retracted in full; all four are concerted.** Every certified *saddle* survived unchanged — the
saddles had always been certified; the intermediates never had.

*(Added 2026-12-31: reaction 7 is not concerted. Its five-coordinate intermediate exists, with no
negative mode at this level either. The structure in the table had stopped 0.162 eV above it and
outside its well. That a structure fails the test does not show that there is no minimum close by.
Added 2027-01-02: nor is reaction 6. Its intermediate was found at the current level, on another way than
the one tested here. At the level of this table it has not been tested.)*

Two further findings from the same audit:

- **The zero of every barrier was uncertified too.** Reaction 5's stored zero is a minimum;
  reactions 6 and 7's are *saddles*; reaction 4's geometry had never been saved at all. A zero that
  is too high *understates* its barrier, so this compounds with the intermediate error rather than
  cancelling.
- **A "reactant complex" of two large molecules is a floppy van der Waals manifold, not a
  structure.** Reaction 6 has three *certified* basins within 0.044 eV. Complex-referenced barriers
  are therefore not uniquely defined at the 0.05 eV level, and which basin the endpoint construction
  fell into was luck.

The fix: report barriers against **separated reactants** (unique, immune to the basin problem, the
conventional gas-phase bimolecular reference — and the reference the published reaction *energies*
already used). The old report had **two different zeros in one document**, misplacing TSs on its
energy diagrams by 0.08-0.23 eV (each reaction's reactant binding energy).

**Rules bought here:** `n_negative == 0` is the *definition* of a minimum, on equal footing with 1
for a TS. Force convergence ≠ stationarity. Anything a shipped number divides by must be archived
alongside it — endpoints are deliverables, not intermediates.

### Phase 5 — Δ-learning: a negative result, then the fix (08-04 → 08-05)

Pre-registered study (`docs/superpowers/specs/2026-08-04-delta-learning-study-design.md`, gates
G1–G6, five dated amendments each declared before the results they govern).

Three foundation-surface probes established one pattern — **locally faithful, globally
untrustworthy**. Then a Δ-model (`E_B3LYP − E_AIMNet2` over a least-squares atomic-energy baseline,
1,245 points, anisotropic Hessian-mode sampling) was trained and gated. **G5 failed: CI-NEB on the
corrected surface failed from cold *and warm* starts.**

The diagnostic that turned the failure into a result: a warm band threaded through the *true* TS
showed the corrected surface is **quantitatively right along the true reaction channel** (+1.27 eV
against the certified +1.29) and carries a **+14.5 eV phantom wall** on the interpolated TS→product
segment. CI-NEB's climbing image is the highest-energy interior image, so one phantom anywhere on
the band outcompetes the true saddle. **A good surface can be a bad search space.**

The fix was algorithmic, not architectural. The production pipeline *never cold-jumps*: its
restrained drive is a **continuation method** — each point relaxes from the previous relaxed point —
so the walk stays inside the physical valley by construction and never enters the extrapolation
regions where phantom walls live. Running that identical protocol on the corrected surface found the
held-out reaction's TS in **49 s with zero DFT**; DFT accepted it in **2 steps** and certified
`n_negative = 1`. **≈33× cheaper (0.2 vs 6.4 GPU-h).**

An ablation showed the drive also succeeds on *raw* AIMNet2 (seed 0.286 Å vs 0.149 Å): **the
continuation search is the load-bearing part**; the Δ-correction bought ~2× on seeds and ~3× on
barrier estimates.

**Leave-one-out over the four-reaction family** (each fold excludes all of the holdout's data) bounds
the transfer claim: **2/4 holdouts yield a DFT-certified, IRC-connected TS** (one of them a *new*
certified conformer no earlier run had found); **1/4 reproduces the DFT drive stage's outcome
exactly, including its known index-2 pathology**; **1/4 — acyclic chemistry, outside the training
span — fails loudly and is caught by certification in 16 solves.**

### Phase 6 — The ensemble stage, and the surface turning out to be swappable (08-06 → 08-07)

Porting the *conformer-ensemble* stage (the pipeline's most expensive, 14.9–22.2 GPU-h/reaction)
required asking the learned surface for three different things, and getting three different answers:

| what the surface was asked for | verdict |
|---|---|
| **geometry** (refine every ensemble sample) | **excellent** — 0.03–0.4 Å from the DFT landing of the same sample |
| **curvature** (count Hessian eigenvalues) | **unusable** — index 4–12 where DFT says 1 or 2 |
| **energy ranking** (pick the champion) | **not at the deciding scale** — errors exceed the 0.04–0.2 eV conformer gaps |

The curvature failure has a mechanism: an h-sweep shows the Δ-corrected Hessian is **h-dependent by
100×** while raw AIMNet2's is h-stable to four digits. **The Δ-correction improves gradients and
destroys curvature** — it is trained on energies and forces and never on second derivatives, so
finite differences read its *gradient roughness*. What survives on every surface is the **dominant
eigenvector**, which is why mode-following refinement works regardless.

So the stage was redesigned to ask only what the surface can give: refine all samples → screen on
**connectivity** using the dominant mode → rank → **DFT certifies**. On the elimination reaction
this rejected a certified `n_neg = 1` saddle sitting at a *lower* barrier that connects nothing —
the discrimination that had cost the all-DFT pipeline two ~3 GPU-h champion verifications — and
handed DFT exactly one geometry (**≈47×**).

Then the last week's result. A **newer foundation surface trained by someone else** (eSEN/UMA on
OMol25: ωB97M-V/def2-TZVPD, 83 elements including Si and Cl, conformers and reactive structures in
training) was dropped in behind the same PES protocol — a 40-line adapter, no retraining:

- On the ring-opening holdout its five ensemble landings sit **0.034–0.046 Å** from their DFT
  counterparts with barrier errors **≤ 0.055 eV**, and it **ranks the champion correctly** where our
  trained surface did not. DFT certified **one** geometry: 1 step, 2 SCF solves, `n_negative = 1`,
  **+1.292 eV against the classical +1.291**. Ensemble stage ≈7× → **≈60×**; end to end **0.46 vs
  21.3 GPU-h ≈47×**.
- On the elimination reaction **the same swap breaks the connectivity screen** — it passes the
  conformer saddle and would rank it first. The cause is not accuracy but **resolvability**: that
  saddle's reaction mode is −0.0124 Ha/Å² in DFT, and the two surfaces report −0.0045 and −0.0496.
  A near-flat mode is noise on every surface tested.

**The honest reading:** the Δ-learning apparatus was built to close a gap that a better foundation
model closes for free. What survives a surface swap — and what the speedups actually rest on — is
the **search protocol and the acceptance discipline**. The reported speedups should be read as lower
bounds that improve as foundation surfaces do.

### Phase 7 — Packaging and what running the tool uniformly found (08-13 → 08-14)

The pipeline was lifted out of 66 scratch scripts into the **`tsfind` package** (CLI:
`doctor / list / inspect / verify / endpoints / search / certify / run / report`; three stages as
three processes because torch and cupy cannot share one; 42 tests; `GUIDE.md` as the entry
point). Packaging forced three latent rules into the open: the `auto` drive policy keys on whether
the *substrate* has a ring (the "is a changing bond in a ring" version mis-drives reaction 6);
connectivity thresholds became covalent-radius ratios; and certification walks down the ranking
until something certifies instead of taking a fixed top slice.

Run end to end on all four reactions, the packaged tool reproduced three to 0.001–0.004 eV — and on
reaction 6 it landed on the same stationary point the conformer audit had rejected as a
non-connecting "conformer saddle" and found that it **does** connect, 0.035 eV below the shipped
champion. Adjudicated by the reaction-mode eigenvector (both breaking bonds lengthen, both forming
bonds shorten — the four-centre signature; 47 % of the mode's motion on the four reacting atoms).
The original rejection came from an IRC landing that had stopped on a slope — the same artefact the
audit itself had already corrected once elsewhere. Recorded as a **pending revision (+0.892 →
+0.857 eV), not applied**, because it changes a delivered number.

For the vendor's own re-verification, all four transition states were re-certified from scratch
(all `n_negative = 1`) with properly mass-weighted harmonic frequencies (−1062, −434, −129,
−680 cm⁻¹), and a Gaussian cross-check package was exported with verified level-of-theory mapping
(PySCF's `b3lyp` = libxc 402 = Gaussian's VWN3-based B3LYP) — `deliverable/gaussian-verification/`.

---

## 3. The pipeline as it stands

```
mapped SMILES ─┬─► fragment relax + rigid-body placement ──► endpoints (binding −0.6…+0.05 eV)
               │                                                   │
               └─► RXNMapper (4/4 recovered, H by H-count delta)    │
                                                                    ▼
   ┌───────────────────────── NN SURFACE (claims nothing) ──────────────────────┐
   │  STAGE 1  restrained continuation drive (13 pts) → Bofill refine → seed    │
   │  STAGE 2  refine all generator samples → connectivity screen (dominant     │
   │           mode, free relaxation) → plausibility filter → rank              │
   └───────────────────────────────────┬────────────────────────────────────────┘
                                       ▼
   ┌──────────────────────── DFT (sole arbiter) ────────────────────────────────┐
   │  short refine (1–2 steps) → analytic Hessian, grid_response=True           │
   │  → n_negative == 1 → IRC connectivity on RELAXED landings                  │
   │  → barrier vs separated reactants, with every reference geometry archived  │
   └────────────────────────────────────────────────────────────────────────────┘
```

**Division of labour:** the learned surface does all exploration — drives, saddle walks, conformer
refinement, connectivity screening — and claims nothing. DFT does acceptance only. Every shipped
number is DFT-certified; the NN never has the last word.

**Why errors are cheap rather than rare:** each stage's failure mode is caught by the next at a cost
far below the work it saved — out-of-span drive failure by certification (16 solves), wrong ensemble
ranking by certifying survivors (12 solves), a seed refining to a different saddle by the index
verdict that was needed anyway. *One exception, currently open:* the near-flat-mode screen failure is
not caught by the Hessian (the wrong saddle is a real saddle) — only a DFT IRC rejects it.

---

## 4. Everything tested

### 4.1 Search algorithms

| method | on what | verdict |
|---|---|---|
| relaxed scan + eigenvector-following refine | DFT, small systems | **works**; shortest path for a single small reaction (~170 SCFs) |
| CI-NEB | DFT, this repo | fails on these systems |
| CI-NEB | toy e3nn, MACE-MP-0, AIMNet2, AIMNet2+Δ | **fails on all four**, cold *and* warm start — structural, not tuning |
| **restrained continuation drive + Bofill** | DFT and every NN surface | **the production method.** Stays in the valley by construction |
| RitS flow-matching TS generator | mapped SMILES → 3D TS | **useful**: 15/20 samples within 0.3 Å of DFT cores *despite Si being out of distribution*; now the ensemble stage's input |
| displace-and-minimise IRC | DFT | works except on flat plateaus (the silylene wall) |

### 4.2 Potential-energy surfaces

Measured on the same task: the label-free force probe at reaction 7's five certified saddles (at a
certified stationary point the true force is zero, so ‖F‖ **is** the error) and conformer ranking
against the certified DFT order.

| surface | trained by us? | ‖F‖ at certified saddles (Ha/Å) | conformer ranking (max pairwise error) | verdict |
|---|---|---|---|---|
| 2-layer e3nn, lmax=1, ~1k labels | yes | 0.15+ | — | **gate-1 negative**: overfits, ridge distorted both ways |
| MACE-MP-0 (materials FM) | no | 0.025–0.052 | — | local trust; band explodes on isolated molecules |
| AIMNet2 (molecular FM, ωB97M) | no | 0.036–0.053 | ρ +0.40, 0.269 eV, champion **miss** | good locally, wrong channel globally |
| **AIMNet2 + Δ** (the incumbent) | **yes** | 0.037–0.054 | ρ +0.90, 0.158 eV, champion hit | +2× seeds, +3× barriers vs raw; **curvature destroyed** |
| GFN2-xTB (semi-empirical) | no | 0.013–0.019 | ρ +1.00, 0.139 eV, champion hit | physics-based, graceful extrapolation, native Si/Cl |
| **eSEN-sm (OMol25)** | no | **0.0067–0.0129** | ρ +0.90, 0.049 eV, champion hit | best forces; **ran the full pipeline at ≈47× end to end** |
| **uma-s-1p1 (OMol25)** | no | 0.0079–0.0157 | **ρ +1.00, 0.031 eV**, champion hit | best ranking of anything tested |

### 4.3 Accelerations proposed, measured, and kept or killed

| candidate | measurement | verdict |
|---|---|---|
| analytic Hessian with `grid_response=True` | 966 s → **194 s** at 26 atoms; sum rule 3.5e-7 | **kept** — and it removed the h-sweep entirely |
| Bofill Hessian updates (`hessian_recompute=k`) | 2·3n gradients/step → ~1 | **kept**, with guards that pay for an exact Hessian when the followed mode rotates |
| CUDA MPS parallel gradient map | 2.2× at 4 workers (26 atoms) | **kept**; 33-atom runs OOM above 2 workers |
| SCF warm-start for FD-Hessian displacements | **8.6e-4** eigenvalue deviation (2000× the cold baseline) for only **1.12×** wall | **rejected** — the error lands exactly at the 1e-3 scale certification decides on |
| Bofill final-spectrum screen as a filter | — | **rejected** as a filter, kept as informational |
| NN surface for the drive stage | seed 0.149 Å, DFT accepts in 2 steps | **kept — ≈33×** |
| NN surface for the ensemble stage | screen correct, one geometry to DFT | **kept — ≈15–60×** |
| NN Hessian index as a screen | index 4–12 where DFT says 1–2, on both surfaces | **rejected, with mechanism** |
| NN energy ranking as champion selector | error 0.031–0.158 eV vs 0.04–0.2 eV gaps | **conditional** — fine on OMol25 surfaces, not on ours |

### 4.4 Inputs and automation

| item | result |
|---|---|
| RXNMapper on Si chemistry (out of distribution) | **4/4 vendor mappings recovered** — heavy-atom bond changes exact; H transfer recovered deterministically from per-heavy-atom H-count deltas |
| permutation-invariant RMSD (Hungarian within element classes ⊗ Kabsch) | necessary: per-index RMSD overstated one structure difference 2.45 → 1.33 Å and produced a wrong conclusion |
| anisotropic Hessian-mode sampling for training data | **0 nuclear-overlap rejects in 120** vs 25/1010 for isotropic Gaussian |

---

## 5. Results delivered

### 5.1 Vendor barriers (eV), and how they moved

| reaction | atoms | first delivered | after conformer audit | **vs separated reactants (recommended)** | vs deepest certified complex |
|---|---|---|---|---|---|
| 4 — acyclic condensation | 26 | +2.015 | +1.545 | **+1.405** | +1.716 |
| 5 — 4-ring opening | 27 | +1.208 | +1.005 | **+0.789** | +1.084 |
| 6 — 6-ring + HCl elimination | 33 | +1.331 | +0.892 | **+0.735** | +1.117 |
| 7 — 6-ring opening | 33 | +1.617 | +1.291 | **+1.229** | +1.503 |

All four saddles are certified `n_negative = 1` with IRC connectivity on relaxed landings. All four
published *mechanisms* (stepwise via pentacoordinate silicate) were retracted. For reactions 4 and 5 no
intermediate has been found, and they are described as concerted four-centre metathesis. Reactions 6 and
7 go in two steps through a five-coordinate intermediate, certified on 2027-01-02 and 2026-12-31. The
barriers at the current level are in `docs/HANDOFF.md`.

### 5.2 Cost, per reaction

| era | drive stage | ensemble stage | total |
|---|---|---|---|
| all-DFT (as measured) | ≈6.4 GPU-h | 14.9–22.2 GPU-h | **≈21 GPU-h** |
| NN surface, our trained Δ-model | 0.2 GPU-h (**33×**) | 1.0–0.47 GPU-h (**7–47×**) | ≈1.5 GPU-h |
| **NN surface, OMol25 (untrained)** | 0.21 GPU-h | **0.25 GPU-h (≈60×)** | **0.46 GPU-h (≈47×)** |

Project total to date: **≈55 GPU-h** of vendor-scale DFT plus ≈18 GPU-h of ML study. Roughly a
quarter of the DFT spend went to lessons — wrong endpoints, wrong drive coordinates, OOMs, and the
nine-day analytic-Hessian misdiagnosis — all one-time costs whose rules are now written down.

---

## 6. What is open

| # | item | why it matters |
|---|---|---|
| ~~1~~ | ~~Resolvability guard~~ **done (2026-08-13)**: implemented as `min_mode = 0.05` in `tsfind.ensemble`; on reaction 6 it correctly flags the soft candidates and defers their connectivity to a DFT IRC | closed |
| 2 | **Widen the training span to acyclic chemistry** | rxn-4-type systems are out of span and fail loudly |
| 3 | **Curvature supervision** (Hessian-vector-product training) | the measured weakness of any energy/force-trained correction; would make an NN index screen possible |
| 4 | Predictive in/out-of-span signal (fold-ensemble disagreement) | today the span criterion is qualitative (ring vs acyclic) |
| 5 | Paper: journal formatting and figures | draft complete at `docs/paper/draft.md` |
| 6 | **Four vendor-facing decisions, deliberately left to the project owner** | (a) which reference the deliverable leads with — recommendation: separated reactants; (b) whether to proactively disclose the two-zeros inconsistency in the earlier report (energy diagrams place the TS 0.08-0.23 eV too low relative to the product); (c) whether current TS precision suffices to ship — the vendor's Gaussian cross-check package has been delivered (`deliverable/gaussian-verification/`); (d) whether to adopt the reaction-6 revision, +0.892 → +0.857 eV (`docs/results/2026-08-13-packaged-pipeline-validation-and-rxn6-discrepancy.md`) |
| 7 | Long-parked: SiH₄ label-quality wall | needs a higher level of theory (strong correlation, frac-occ 1.72), not more search |

---

## 7. The transferable lessons

1. **A claim requires a Hessian.** Force convergence is not stationarity: on 26–33-atom systems with
   soft torsions, `fmax < 0.006` is satisfied 0.8–1.1 eV above the floor of a shallow valley.
2. **Certify the zero as carefully as the saddle.** Errors in the reference compound with errors in
   the TS rather than cancelling, and a two-molecule "complex" is a manifold, not a structure.
3. **The usable-or-not criterion for a learned surface is not average accuracy** — it is whether the
   *search algorithm's query distribution* falls inside the *surface's trust region*. Band methods
   are global and hostage to their worst segment; continuation methods are local and stay where the
   surface is good.
4. **Ask a learned surface only for what it can give.** Positions: yes. Dominant eigenvector: yes.
   Eigenvalue counts and 0.1 eV energy differences: no — measure it per surface rather than assuming.
5. **Design for recoverability, not accuracy.** In a certified pipeline the right question about a
   model error is not "how rare is it" but "what does it cost to catch".
6. **When an observation admits several explanations, find the independent measurement that
   separates them** — the sum-rule identity exposed the analytic-Hessian misdiagnosis, an h-sweep
   exposed the Δ-model's curvature roughness, and a certified-geometry re-rank exposed that half of
   a "ranking failure" was actually geometry.

---

## Appendix — document index

| date | document | what it settles |
|---|---|---|
| 07-06 | `2026-07-06-first-gpu-diagnosis.md` | GPU DFT baseline and profiling |
| 07-10/11 | `2026-07-10-hcn-hnc-first-ts-attempt.md`, `2026-07-11-first-verified-ml-ts.md` | first verified TS; toolbox validation |
| 07-11 | `2026-07-11-sih4-elimination-attempt.md` | the SiH₄ label-quality wall |
| 07-18 | `2026-07-18-sihcl3-first-si-family-ts.md` | first Si-family TS |
| 07-20 | `2026-07-20-bimolecular-endpoint-construction.md`, `-restrained-drive-coordinate-choice.md` | the two methodology documents the pipeline rests on |
| 07-20 | `2026-07-20-rxn4-first-vendor-scale-ts.md` | first vendor-scale TS |
| 07-22/23 | `2026-07-22-rxn5-ring-opening-ts.md`, `2026-07-23-rxn6-and-stepwise-mechanism-synthesis.md` | reactions 5 and 6 |
| 07-24 | `2026-07-24-benchmark-final.md`, `2026-07-24-silylene-plateau-wall.md` | benchmark close; the reverse-barrier selection rule |
| 07-25 | `2026-07-25-family-transfer-gate1-negative.md`, `2026-07-25-rxnmapper-feasibility.md` | in-house surface fails gate 1; mapping automated |
| 07-26/28 | `2026-07-26-rxn4-barrier-correction-and-rits-eval.md`, `2026-07-28-conformer-audit-final.md` | conformer ensembles; barriers corrected 0.20–0.47 eV |
| 07-29/30 | `2026-07-29-warmstart-and-screen-negative.md`, `2026-07-30-analytic-hessian-grid-response.md` | two accelerations killed, one 5× kept |
| 07-31 | `2026-07-31-uncertified-intermediates-four-mechanisms-retracted.md` | **the audit**: four mechanisms retracted, both references defined |
| 08-05 | `2026-08-05-delta-learning-study-results.md`, `-nn-pipeline-finds-holdout-ts.md` | the negative result, the fix (33×), and the LOO boundaries |
| 08-06 | `2026-08-06-nn-conformer-ensemble-stage.md` | the ensemble stage ports; NN curvature rejected with mechanism |
| 08-07 | `2026-08-07-ranking-probe-and-baseline-comparison.md`, `-omol25-surface-swap.md` | surfaces compared; OMol25 at ≈47× end to end |
| — | `docs/results/cost-ledger.md`, `acceleration-roadmap.md` | measured costs and the acceleration backlog |
| — | `docs/superpowers/specs/2026-08-04-delta-learning-study-design.md` | the pre-registered study with all dated amendments |
| — | `docs/paper/draft.md` | full paper draft |
