# Design — DFT PES adapter for saddle search

Python 3.12, `uv`, same repo. Follows the saddle-CINEB milestone (master `d975dd1`). **This wires the
analytic-validated CI-NEB to a real quantum-chemistry surface: an adapter that presents the DFT
backend's energy + gradient through the `PES` protocol, so `cineb` can operate on a real molecule.
Scope stops at the adapter and its correctness — running a full reaction NEB to a real TS (expensive)
is the next milestone.**

> **Why (grounded, not speculative):** the CI-NEB from the previous milestone is validated on analytic
> potentials but has never touched a real PES. The one new risk is the coupling: flat-vector ⇄
> molecule reshape, `Species` construction, Ha/Bohr→Ha/Å unit conversion, and gradient SIGN. Before
> speccing, a prototype adapter's analytic gradient was checked against the finite difference of the
> DFT energy on a displaced H₂O: max abs diff 1.08×10⁻⁵ (gradient norm 0.81). Units, sign, reshape all
> correct. Note the ML-model L3 dependence does NOT apply here — CI-NEB needs only energy+gradient, and
> the DFT backend provides both without L3 features.

---

## 0. Grounding (measured on this stack)

- `compute_gradient(species, cfg, backend)` returns the nuclear gradient (n,3) in Ha/Bohr from one
  ladder-walked converged solve; `run_scf(...).energy` gives the energy (Ha).
- Adapter gradient = `compute_gradient(...) / 0.52917721` (repo Ha/Bohr→Ha/Å convention, data.py),
  flattened. On displaced H₂O it matched central finite differences of `run_scf` energy to max abs
  diff 1.08×10⁻⁵ — validating reshape, `Species` build, unit direction, and sign.
- DFT-NEB-to-convergence cost: each energy or gradient call is a full SCF; CI-NEB evaluates ~n_images
  energies + ~n_images gradients PER iteration over hundreds of iterations → thousands of SCFs. Hence
  a real reaction NEB is deferred; this milestone validates the adapter, not TS discovery.

---

## 1. Components

### `atomistic_foundation/saddle/dft_pes.py` — `DFTPES` adapter
- `DFTPES(symbols: Sequence[str], cfg, backend, *, charge: int = 0, mult: int = 1)` — fixed chemical
  identity; the saddle search varies only geometry.
- `energy(x: np.ndarray) -> float`: reshape flat `x` (shape `(3n,)`, Ångström) to `(n,3)`, build a
  `Species`, return `run_scf(...).energy` (Ha). Raises (propagates `run_scf`'s honest non-convergence)
  rather than returning a bogus number.
- `gradient(x: np.ndarray) -> np.ndarray`: `compute_gradient(...)` (Ha/Bohr) `/ 0.52917721` → Ha/Å,
  flattened to `(3n,)`. Same reshape/`Species` construction as `energy`.
- Implements the existing `PES` protocol structurally (energy/gradient on a flat vector) — no code
  change to `pes.py` or `neb.py`.
- **Known cost (documented, not hidden):** `energy` and `gradient` each run an independent SCF; a
  combined energy+gradient primitive and geometry caching are deferred to the real-reaction milestone
  where NEB cost actually bites.

### Tests (slow, real DFT)
- **Gradient correctness (the load-bearing test):** on a displaced H₂O geometry, `DFTPES.gradient(x)`
  matches the central finite difference of `DFTPES.energy` within a tight tolerance (grounded max diff
  1.08×10⁻⁵; assert `allclose(atol=2e-3)`). This validates units, sign, reshape, `Species` build.
- **Integration smoke:** `cineb` runs on a `DFTPES` for a few iterations (small `n_images`, tiny
  `max_iter`) and returns a `NEBResult` with finite band energies and `converged is False`. Proves the
  validated CI-NEB and the adapter compose end-to-end WITHOUT claiming a converged TS.

---

## 2. Honest-reporting rules (binding)

- The gradient is validated against finite differences — never assumed. If it does not match, that is
  a real bug to fix, not a tolerance to loosen.
- The milestone does NOT claim to find a transition state. The integration smoke test asserts the
  composition runs and honestly reports `converged is False` for a starved run — it must not assert a
  TS was found.
- `energy`/`gradient` propagate `run_scf`/`compute_gradient` non-convergence (they raise) — the adapter
  never fabricates an energy or gradient for a non-converged geometry.
- The redundant-SCF cost is stated in code and spec, not silently accepted or hidden.

---

## 3. Milestone & acceptance

**Accept:** `DFTPES` presents DFT energy (Ha) and gradient (Ha/Å, flat) through the `PES` protocol;
its gradient matches finite differences on displaced H₂O (max diff ≲ 2×10⁻³); `cineb` runs on a
`DFTPES` and returns a finite band with `converged is False` for a starved run. Heavy DFT tests
`slow`-marked; existing suite (incl. analytic CI-NEB) stays green.

**Out of scope (deferred):** combined energy+gradient primitive / geometry caching; running a reaction
NEB to a converged TS (cost — needs caching/GPU, next milestone); the ML-PES adapter (hits the L3
per-geometry-SCF dependence); minima/endpoint finding; internal coordinates; non-cpu backends
(`compute_gradient` is cpu-only today).

---

## 4. Risks & caveats

- **Cost, not correctness, is the blocker for real TS finding:** the adapter is correct (grounded);
  the reason we stop here is that a converged DFT-NEB is thousands of SCFs. Stated plainly so the
  next milestone targets caching/performance, not re-validation.
- **cpu-only:** `compute_gradient` raises `NotImplementedError` for non-cpu backends; the adapter
  inherits that limit. Fine for the sto-3g validation; GPU gradient is a separate concern.
- **Finite-difference step:** `h = 1e-3` Å was used in grounding (matched to 1e-5); the test asserts a
  loose `2e-3` tolerance so it is robust to SCF convergence noise, still far tighter than any
  sign/unit error (which would be O(1)).
- **Fixed spin/charge:** the adapter fixes `mult`/`charge`; reactions that change spin state along the
  path are out of scope (and route through the gate/MR machinery separately).
