# Design — multi-composition normalization + cross-composition transfer validation

Python 3.12, `uv`, same repo (`atomistic_foundation/`). Follows the energy-normalization milestone
(master `181b0ac`). **This milestone closes the single-composition caveat that the previous milestone
explicitly flagged: it proves per-element reference subtraction lets one model train jointly across
DIFFERENT compositions and generalize — including to a composition (and its unique element) never
seen in training.**

> **Why (grounded, not speculative):** the energy-normalization milestone validated generalization on
> a single composition (all H₂O), where per-element subtraction is only a constant offset — it could
> not exercise per-element *separation*. This milestone does. All numbers below were measured on this
> stack (pbe/sto-3g, cpu, the CI-size PESModel) BEFORE writing this spec.

---

## 0. Grounding (measured on this stack)

Three compositions — H₂O (O,H), CH₄ (C,H), NH₃ (N,H); elements H/C/N/O — 17 records each, 0 skipped.
Per-element references (real isolated-atom SCF, spin-correct): H −0.4645, C −37.2871, N −53.8150,
O −73.9492 Ha. Raw energies span ≈ 35 Ha across compositions ([−75.2,−75.1] / [−40.0,−39.8] /
[−55.7,−55.5]); per-element subtraction collapses them to comparable O(0.3–0.8) Ha interaction
energies.

- **Exp A — mixed 3-composition held-out (35 train / 16 held-out):**
  - Normalized: held-out energy-MSE 0.00166 (deg 0.03951 → **24× better**), force-MSE 0.02343
    (deg 0.06587 → **2.8× better**). Beats degenerate on BOTH.
  - Raw: held-out energy-MSE 11.8 (deg 222 — the degenerate must straddle the 35 Ha spread), force-MSE
    15.7 (deg 0.066 → **WORSE than zero force**). Raw joint training FAILS (force worse than
    predicting zero). The energy "win" is an artifact of the huge degenerate baseline, not a fit.
- **Exp B — leave-one-composition-out, normalized (train on two compositions, held-out is the third,
  whose unique element was never seen):**
  - Hold-out H₂O (no O in training): energy 9.7×, force 2.6× better than degenerate — BOTH beat.
  - Hold-out CH₄ (no C in training): energy 15×, force 3.6× better — BOTH beat.
  - Hold-out NH₃ (no N in training): energy 2.7×, force 3.1× better — BOTH beat.

Cross-composition transfer works on all three held-out compositions. This is the core result the
milestone encodes as regression tests.

---

## 1. Components

### `atomistic_foundation/pipeline/multi_dataset.py` — pool several seeds into one labeled dataset
- `MultiDatasetResult`: `records: tuple[Record, ...]`, `composition: tuple[str, ...]` (one label per
  record, parallel to `records`), `skipped: tuple[tuple[str, str], ...]` (aggregated, honest).
- `build_multi_dataset(seeds: dict[str, Species], cfg, backend, *, n_perturb, n_scan, seed_rng) ->
  MultiDatasetResult` — for each named seed, call the existing `build_dataset`, tag every resulting
  record with its composition name, and concatenate. Deterministic for fixed `seed_rng`. Skips are
  aggregated across seeds with their composition name in the origin, never dropped.
- Rationale: a thin composition over the existing `build_dataset`; the composition labels are what
  make leave-one-composition-out splitting possible and carry forward to the pretrain campaign. No
  new DFT logic — reuses the labeler wholesale.

### Shared fixture — build the 3-composition dataset + references ONCE
- A module-scoped pytest fixture builds the pooled dataset and computes the H/C/N/O references a
  single time; both slow tests consume it. Building ~51 SCF-labeled geometries twice would needlessly
  double runtime. The fixture returns the `MultiDatasetResult` and the `refs` dict.

### Test — multi-composition generalization + raw-fails contrast (slow, real DFT)
- Build the 3-composition dataset, compute references for H/C/N/O, make normalized examples, split
  mixed 70/30, train, and assert held-out energy AND force both beat the degenerate baseline.
- In the SAME test (shares the one expensive dataset build), train a RAW model on the identical split
  and assert it does NOT beat degenerate on force — proving normalization does real work across
  compositions, not a constant offset. The assertion is on force (the honest discriminator): raw
  force-MSE ≥ degenerate force-MSE. Do NOT assert on raw energy (its "win" is a baseline artifact,
  documented as such).

### Test — leave-one-composition-out transfer (slow, real DFT)
- Reusing the same dataset build, for each composition: train on the other two, evaluate on the
  held-out composition, assert held-out energy AND force both beat that split's degenerate baseline.
- This is the strongest claim: transfer to a composition (and unique element) absent from training.

---

## 2. Honest-reporting rules (binding)

- Every generalization claim is HELD-OUT vs a degenerate (predict-train-mean-energy, zero-force)
  baseline — the honest bar for "learned something that transfers". No absolute-accuracy thresholds.
- The raw contrast is asserted on FORCE only, because raw's energy "win" over degenerate is an
  artifact of the 35 Ha composition spread inflating the degenerate baseline — assert on the honest
  discriminator (force), and document the energy caveat in the test so no one misreads the number.
- If cross-composition transfer does NOT beat degenerate for some held-out composition, report it as a
  real finding; do not loosen the assertion or drop the composition.
- References remain real isolated-atom SCFs at the correct multiplicity (unchanged from prior
  milestone) — never guessed.
- `build_multi_dataset` aggregates skips honestly (composition-labeled), never silently drops a
  non-converged geometry.

---

## 3. Milestone & acceptance

**Accept:** `build_multi_dataset` pools named seeds into one composition-labeled dataset (skips
aggregated, deterministic). A slow test shows the normalized model trains jointly on 3 compositions
and generalizes on mixed held-out (energy AND force beat degenerate), while a raw model on the same
split fails on force. A second slow test shows leave-one-composition-out transfer beats degenerate
(energy AND force) for all three held-out compositions. CI green on CPU (heavy DFT+training
`slow`-marked); existing H₂ and H₂O tests stay green.

**Out of scope (deferred):** larger/more-diverse molecule sets; multi-element-per-heavy-atom molecules;
GPU/batching; the pretrain-scale campaign; TS fine-tuning; open-shell/radical compositions (the gate
and MR paths are separate). This milestone proves multi-composition normalization generalizes and
transfers across compositions on a small real set — not production accuracy or scale.

---

## 4. Risks & caveats

- **Tiny model / tiny set:** the transfer margins are on a small CI-size model and ~17 records per
  composition; they demonstrate that per-element normalization ENABLES cross-composition transfer,
  not that this model is accurate. Production needs more data + a larger model (always the plan).
- **Closed-shell only:** all three seeds are singlets. Open-shell compositions route through the gate
  / MR path and are deliberately out of scope here.
- **Shared element H:** every composition shares H; the unique heavy element differs. Leave-one-out
  therefore tests transfer to an unseen HEAVY element (O/C/N), the meaningful case, while H anchors —
  noted, not hidden.
- **Runtime:** two slow tests, each dominated by one shared 3-composition DFT build (~51 SCF-labeled
  geometries) plus several trainings; both `slow`-marked and excluded from default CI. Grounding run
  completed comfortably; keep epoch counts at the validated 120.
