# Design — atomistic-foundation PES training + learning smoke test

Python 3.12, `uv`, same repo (`atomistic_foundation/`), reusing the M0 model + pipeline.
Follows the model/pipeline/gate/MR work already on `master`. **This is the first milestone that
actually TRAINS the model** — validating the core hypothesis (can the equivariant PES architecture
fit a real DFT potential-energy surface from energies + forces?) at minimum cost, per the design's
pilot-first principle.

> **Why this, why now (honest):** six milestones of scaffolding are merged (model architecture,
> pipeline, gate, real L3, MR hardening) but nothing has ever been trained — the biggest unknown
> (does the model learn a PES / can it be fine-tuned to find TSs?) is completely untested. Perfecting
> the MR/gate machinery before proving the core loop learns is backwards. This milestone closes the
> loop: data pipeline → train → the model demonstrably fits a PES. It is 100% ML engineering, blocked
> on no chemistry (unlike radical MR references, which are parked until eval/gate-calibration).

---

## 0. Grounding (verified on this stack during design)

- Force-matching training works: computing forces with `torch.autograd.grad(E, positions,
  create_graph=True)` makes the force differentiable w.r.t. model parameters, so a force-loss
  backprops (double-backward through the e3nn tensor products). Verified: the tiny `PESModel` fit a
  synthetic energy+force target, loss 0.730 → 0.062 in 60 Adam epochs.
- The existing `PESModel.energy_forces` uses `create_graph=False` (fine for inference/finite-diff
  checks, NOT for training) — training needs its own forward with `create_graph=True`.
- **Unit mismatch (must handle):** `dft_label` forces are Ha/**Bohr** (from `compute_gradient`);
  `Record`/`Species` positions and the model operate in **Ångström**. Training must convert target
  forces to Ha/Ångström (`F[Ha/Å] = F[Ha/Bohr] / 0.52917721`) so model-space forces and targets are
  consistent. This addresses the M0-flagged unit debt at the training boundary.

---

## 1. Components

### `atomistic_foundation/train/loop.py` — the training loop
- `train(model, examples, *, epochs, lr=1e-2, w_energy=1.0, w_force=1.0, seed=0) -> list[float]` —
  Adam over `examples` (a list of `TrainExample(batch, energy, forces)`); per step, loss =
  `w_energy * MSE(E_pred, E_target) + w_force * MSE(F_pred, F_target)`, forces via a
  `create_graph=True` forward so the force-loss trains. Returns the per-epoch loss history.
  Deterministic for a fixed `seed` (torch manual seed + no data shuffling, or seeded shuffle).
- `predict_energy(model, batch) -> float` — inference helper (no grad).

### `atomistic_foundation/train/data.py` — pipeline → training bridge
- `TrainExample` (frozen): `batch: Batch`, `energy: float`, `forces: np.ndarray` (n,3, Ha/Å).
- `record_to_example(record) -> TrainExample` — `record_to_batch(record)` for the geometry/features,
  `record.energy` for the target energy, and `record.forces` **converted Ha/Bohr → Ha/Å**. This is
  the explicit, unit-correct bridge from the data pipeline to training.

### Tests
- **Machinery (fast, synthetic, deterministic):** `train` on a few H₂ geometries with toy
  energy+force targets → final loss < 40% of initial (the loop + force-matching actually optimize).
  Seeded → reproducible. No DFT.
- **Bridge:** `record_to_example` on a hand-built `Record` (Ha/Bohr forces) yields a `TrainExample`
  whose forces are the Ha/Å conversion (assert the factor) and whose `batch` feeds `predict_energy`.
- **Learns a real PES (slow, real DFT):** `build_dataset` a small H₂ bond-scan (~8–10 points), map
  to examples, `train` → training loss drops substantially (e.g. final < 25% of initial), proving
  the architecture fits a *real* DFT PES, not just a toy. `slow`-marked (real SCF).

---

## 2. Honest-reporting rules (binding)

- No fabricated learning claims: the "learns a real PES" test asserts a real training-loss drop on
  real DFT data; it does NOT overclaim generalization. If a held-out check is included, its result
  is reported honestly (and asserted only loosely, since a tiny CI model on a tiny set is not
  expected to generalize strongly) — the milestone's claim is "the machinery trains and fits", not
  "this model is accurate".
- Units are converted explicitly and documented (Ha/Bohr → Ha/Å); no silent mixing of force units.
- The training forward's `create_graph=True` is deliberate and commented (force-matching needs it);
  the existing `energy_forces` (inference) stays `create_graph=False`.
- If the tiny CI model fits poorly even on training data, that is reported as a real finding
  (signal that production needs a larger model), not hidden by loosening the assertion to triviality.

---

## 3. Milestone & acceptance

**Accept:** `train` optimizes a real energy+force loss (force-matching via `create_graph=True`);
`record_to_example` bridges pipeline Records to training examples with correct Ha/Bohr→Ha/Å force
conversion; a synthetic smoke test shows the loop reduces loss deterministically; a `slow` real-DFT
test shows the model fits an actual H₂ DFT PES (training loss drops substantially). CI green on CPU
(real-DFT test `slow`-marked).

**Out of scope (deferred):** minibatching / real dataloaders / GPU training (single-structure loop
is fine for the smoke test); pretraining at scale (50–100k — a compute campaign); TS fine-tuning /
Transition1x; a bigger production model; early-stopping/LR schedules/validation infrastructure;
energy per-atom normalization / reference-energy subtraction (a scaling refinement — noted, deferred).

---

## 4. Risks & caveats

- **The tiny CI model may fit real DFT only roughly.** That is acceptable and informative — the
  milestone proves the training *machinery* and that the architecture *can* reduce a real
  energy+force loss; production accuracy needs a bigger model + more data (always the plan). The
  slow test asserts a loss *drop*, not an accuracy threshold.
- **No energy normalization yet:** absolute DFT energies are large (~ −1 to −100 Ha); the loss is on
  raw energies. For H₂ this is fine; at scale, per-atom/reference-energy normalization matters
  (deferred, noted). The smoke test uses a single small system so the raw-energy loss is well-scaled.
- **Single-structure loop** is O(N_examples) Python — fine for ≤ tens of geometries (smoke test);
  real training needs batching (deferred).
- **`create_graph=True` doubles autograd cost** per step — acceptable for the smoke test.
