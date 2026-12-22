# Design — ML PES adapter (learned surface for saddle search, no SCF)

Python 3.12, `uv`, same repo. Follows the DFT-caching milestone (master `2017604`). **This wires the
analytic-validated CI-NEB to a LEARNED surface: an adapter that presents a trained `PESModel`'s energy
and autodiff gradient through the `PES` protocol — with NO per-geometry SCF. It removes DFT from the
saddle-search loop. Scope stops at a correct, SCF-free adapter; the ACCURACY of the learned surface
(does it find the right TS) depends on training data/scale and is a separate concern.**

> **Why (grounded, not speculative):** the HCN→HNC run showed a DFT-driven NEB is ~98 min and
> impractical because every image evaluation is an SCF. The ML model evaluates without an SCF — the
> only obstacle was the L3 electronic feature, which needs a per-geometry SCF. Grounding settled two
> things: (a) L3 is signal-free on the closed-shell geometries this pipeline samples (fod max 0.0016,
> s² exactly 0, no_occ_dev max 0.0016 over 30 records incl. bond-scans), and training with L3 zeroed
> generalizes identically to training with real L3 (energy 1.04×, force 0.97× — within noise); (b) an
> `MLPES` wrapping an (untrained) model gives an autodiff gradient matching finite differences to
> 8.6×10⁻¹⁰, evaluates in ~217 ms vs DFT's ~4900 ms/SCF, and CI-NEB runs on it in 3.7 min vs 98 min.
> So: drop L3 (feed zeros) for the closed-shell fast path, and wrap the model as a PES.

---

## 0. Grounding (measured on this stack)

- **L3 is droppable (closed-shell):** over 30 records (H₂O+CH₄, perturbations + bond-scans), all L3
  columns are ≈0 (fod max 0.0016, s² 0, no_occ_dev max 0.0016; 0/30 records with fod>0.05). Train
  with-L3 vs L3-zeroed → held-out energy 1.04×, force 0.97× (identical within noise). L3 carries no
  signal here → feeding zeros at inference is in-distribution.
- **MLPES is correct and SCF-free:** autodiff gradient vs central finite-diff max abs diff 8.6×10⁻¹⁰;
  no backend/SCF involved. Evaluation ~217 ms/call (CPU, tiny model — Python/e3nn overhead, not
  compute); CI-NEB on it 220 s for 200 iters vs DFT's 5863 s. Speed unlock is ~23–27× here (order-of-
  magnitude gains need GPU/batching — deferred), but the SCF is gone from the loop.

---

## 1. Components

### `atomistic_foundation/saddle/ml_pes.py` — `MLPES` adapter
- `MLPES(model, symbols, *, electronic_feat=None)` — wraps a trained `PESModel`. Fixed chemical
  identity (`symbols`); `x` is a flat (3n,) Ångström coordinate vector, same convention as `DFTPES`.
- `energy(x) -> float`: build the batch (L2 from `symbols` + L3 = `electronic_feat` or zeros), return
  `model.energy(batch)` (a float). NO SCF, NO backend.
- `gradient(x) -> np.ndarray`: `model.energy_forces(batch)` gives forces `= −∇E` (Ha/Å); return the
  gradient `−forces`, flattened. Autodiff, no SCF.
- `electronic_feat` defaults to zeros — the closed-shell fast path (grounded L3≈0). A caller MAY pass
  a fixed `(n,3)` L3 (e.g. an open-shell case), but per-geometry L3 (which needs an SCF) is out of
  scope — the point of this adapter is to avoid the SCF.
- Structurally implements the existing `PES` protocol — no change to `pes.py`/`neb.py`.

### Tests (all FAST — no DFT; the fast test suite IS the demonstration)
- **Gradient correctness:** on an untrained `PESModel` (a valid energy function regardless of
  training), `MLPES.gradient(x)` matches the central finite difference of `MLPES.energy` (grounded
  8.6×10⁻¹⁰; assert `allclose(atol=1e-5)`). Validates autodiff, units (Ha/Å), sign, reshape.
- **SCF-free / L3-optional:** `MLPES` is constructed with NO cfg/backend and evaluates without any
  SCF; the default L3 is zeros; passing a nonzero `electronic_feat` changes the energy (proving L3 is
  wired through), and the default equals passing explicit zeros.
- **Integration:** CI-NEB runs on an `MLPES` end-to-end and returns a finite `NEBResult` (composition
  of the validated NEB and the adapter on a learned surface).

---

## 2. Honest-reporting rules (binding)

- The gradient is validated against finite differences — never assumed. If it does not match, that is
  a bug to fix, not a tolerance to loosen.
- The milestone delivers a CORRECT, SCF-free adapter. It does NOT claim the learned surface is
  ACCURATE — CI-NEB finding the *right* TS depends on training data and model scale, which this
  milestone does not address. Any integration test asserts only that the composition RUNS and returns
  finite values, never that a correct TS was found.
- The speed claim is stated honestly: ~23–27× vs DFT on this CPU/tiny-model setup (≈217 ms/eval),
  NOT orders of magnitude; the large speedups need GPU/batching (deferred). The real, unconditional
  win is architectural: no SCF in the loop.
- L3-dropping is validated ONLY where L3≈0 (closed-shell, grounded). Strong-correlation/open-shell
  geometries have nonzero L3 and route through the gate; the adapter keeps the ability to pass L3.

---

## 3. Milestone & acceptance

**Accept:** `MLPES` presents a trained model's energy (float) and autodiff gradient (flat Ha/Å)
through the `PES` protocol with NO SCF/backend; its gradient matches finite differences on an
untrained model (max diff ≲ 1×10⁻⁵); it defaults to L3=zeros and honors a passed `electronic_feat`;
CI-NEB runs on it and returns a finite result. All tests fast (no DFT) and in default CI. Existing
suite stays green.

**Out of scope (deferred):** training a model whose learned surface is accurate enough to find the
*correct* HCN→HNC TS (needs reaction training data + scale); GPU/batched evaluation for order-of-
magnitude speed; per-geometry L3 prediction for the strong-correlation regime; endpoint minimization;
NEB resume / correct molecular fmax criterion (separate saddle-search improvements).

---

## 4. Risks & caveats

- **Learned-surface accuracy is unaddressed:** a tiny, lightly-trained model produces a rough surface;
  CI-NEB may not find a chemically-correct TS on it. This milestone validates the ADAPTER (correct +
  SCF-free), not the surface. Stated plainly so the next step targets data/scale, not re-validation.
- **L3=0 only valid for closed-shell:** grounded here; a near-dissociation/open-shell geometry would
  have nonzero L3 that zeros would misrepresent. The adapter allows passing L3; automatic per-geometry
  L3 (needing an SCF) is deliberately excluded — it would reintroduce the cost we removed.
- **Speed is modest at this scale:** 217 ms/eval on CPU is overhead-bound; the architectural win (no
  SCF) is unconditional, but the wall-clock multiple (~23×) will only become orders of magnitude with
  GPU/batching. Not overstated.
- **Normalized energy:** the model predicts the reference-subtracted interaction energy; NEB depends
  on gradients and relative energies (offset-invariant), so a learned normalized surface is correct
  for saddle search. Noted, not a problem.
