# Design — energy normalization + H₂O generalization validation

Python 3.12, `uv`, same repo (`atomistic_foundation/`), reusing the training milestone (loop + bridge)
already on `master`. Follows the H₂ PES-training milestone. **This milestone fixes the energy-scale
limitation that blocks training on anything past H₂, and validates that the model then generalizes
to held-out geometries on a real molecule (H₂O).**

> **Why (grounded, not speculative):** the H₂ training milestone worked partly by luck — H₂'s total
> energy is small (≈ −1.1 Ha). Measured on H₂O: absolute energy ≈ −75.2 Ha (oxygen core), while the
> geometry-dependent variation is only ≈ 0.08 Ha. Training on raw energies **fails completely** on
> H₂O (train energy-MSE 0.19, force-MSE 4.72 — doesn't even fit the training set; held-out worse than
> a degenerate baseline). Subtracting per-element **isolated-atom reference energies** (E_H, E_O) so
> the target is the small interaction energy **fixes it**: the model then trains (train energy-MSE
> 1e-5) and **generalizes** to held-out geometries — held-out energy 7.6× and force 4× better than a
> degenerate predict-mean/zero-force baseline. All numbers verified on this stack before writing this.

---

## 0. Grounding (measured on this stack)

- Raw-energy H₂O training: TRAIN energy-MSE 0.19 / force-MSE 4.72; HELD-OUT worse than degenerate on
  both — training fails.
- Isolated-atom references (spin-correct: H doublet, O triplet), pbe/sto-3g: E_H ≈ −0.4645,
  E_O ≈ −73.9492 Ha. Normalized H₂O target range ≈ 0.084 Ha.
- With reference subtraction: TRAIN energy-MSE 1e-5 / force-MSE 3e-3; HELD-OUT energy-MSE 1.5e-4
  (deg 1.1e-3) / force-MSE 1.3e-2 (deg 5.3e-2) → **beats degenerate on both**. Forces are unchanged
  by a constant per-atom reference (dE_ref/dx = 0), so only energies are shifted.

---

## 1. Components

### `atomistic_foundation/train/normalize.py` — per-element reference energies
- `_ATOM_GROUND_MULT`: ground-state atomic spin multiplicities for the anchor elements
  (H:2, C:3, N:4, O:3, F:2, Si:3, P:4, S:3, Cl:2) — needed so each isolated-atom SCF is spin-correct.
- `reference_energies(elements: Iterable[str], cfg, backend) -> dict[str, float]` — for each distinct
  element, run an isolated-atom SCF at its ground-state multiplicity and return its total energy.
  Raises for an element not in the table (no guessed multiplicity). Deterministic.
- The reference for a structure is `sum(refs[element] for element in atoms)`; subtracting it leaves
  the geometry-dependent interaction energy (small, O(0.1) Ha), which is what the model learns.

### `atomistic_foundation/train/data.py` — reference-aware bridge (extend)
- `record_to_example(record, refs: dict | None = None) -> TrainExample` — unchanged when `refs is
  None` (H₂-era behavior preserved); when `refs` is given, the target energy becomes
  `record.energy − sum(refs[a[0]] for a in record.atoms)`. Forces are unchanged (reference is a
  per-atom constant). Backward-compatible (new optional arg).

### Test — H₂O generalization (slow, real DFT)
- Build a real H₂O dataset (bond-scan + perturbations → real energy variation), compute references,
  make normalized examples, split train/held-out, train, and assert the trained model **beats the
  degenerate baseline on held-out for BOTH energy and force** — i.e. it genuinely learned the PES and
  generalizes, not overfit. `slow`-marked.

---

## 2. Honest-reporting rules (binding)

- The generalization claim is asserted on HELD-OUT geometries vs a degenerate (predict-train-mean-
  energy, zero-force) baseline — the honest bar for "learned something that transfers". Do NOT assert
  an absolute accuracy threshold, and do NOT evaluate only on the training set (that only shows
  overfitting). If the model does NOT beat degenerate on held-out, report it as a real finding, do
  not loosen the assertion.
- Reference energies are REAL isolated-atom SCFs at the correct multiplicity — never guessed or
  hardcoded (the table holds only multiplicities, the physics input; energies are computed).
- `reference_energies` refuses (raises) for an element whose ground-state multiplicity is not in the
  table — no invented spin state.
- Forces are explicitly noted as reference-invariant; the normalization touches only energies.
- `record_to_example(refs=None)` keeps the exact prior behavior — the H₂ tests must stay green.

---

## 3. Milestone & acceptance

**Accept:** `reference_energies` computes spin-correct isolated-atom references (H≈−0.46, O≈−73.95);
`record_to_example(record, refs)` subtracts the per-structure reference (forces unchanged); a slow
real-DFT test shows the normalized model TRAINS on H₂O and GENERALIZES — held-out energy AND force
error both beat the degenerate baseline. CI green on CPU (heavy DFT+training `slow`-marked); the
existing H₂ training tests stay green.

**Out of scope (deferred):** least-squares "self-energy" fitting (isolated-atom refs are cleaner and
verified; the fit variant is an alternative, not needed now); per-atom energy variance scaling /
force weighting tuning; multi-molecule / multi-composition datasets; batching/GPU; the pretrain-scale
campaign; TS fine-tuning. The milestone proves normalization makes training generalize on a real
molecule — not production accuracy.

---

## 4. Risks & caveats

- **Single-composition caveat:** for a dataset of one molecule (all H₂O), every structure has the
  same reference, so subtraction is effectively a constant offset — sufficient to fix the energy-
  scale problem and validate generalization here. The per-element form matters for multi-composition
  data (the real use), and is implemented that way so it carries forward; the smoke test just can't
  exercise the per-element separation with one composition (noted, not hidden).
- **Isolated-atom SCF convergence:** open-shell atoms (O triplet) must converge; verified (E_O
  computed). `reference_energies` relies on `run_scf`'s honest non-convergence (it raises), so a
  non-converged atomic reference cannot silently produce a wrong offset.
- **Tiny CI model / tiny dataset:** the generalization margin (7.6×/4×) is on a small H₂O set with a
  small model; it demonstrates that normalized training generalizes, not that this model is accurate.
  Production needs more data + a larger model (always the plan).
