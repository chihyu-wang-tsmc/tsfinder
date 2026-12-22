# Design — CI-NEB saddle-search machinery (PES-decoupled, analytic-validated)

Python 3.12, `uv`, same repo. Follows the multi-composition-validation milestone (master `29ad577`).
**This is the first brick of transition-state finding: a correct, tested climbing-image NEB that
locates a saddle on any potential exposing energy + gradient. It deliberately stops at the algorithm
+ analytic validation — wiring it to a DFT or ML PES is the next milestone.**

> **Why (grounded, not speculative):** the project's endgame is finding transition states, but the
> repo has NO saddle-search or reaction-path machinery (verified by grep). Before speccing, a minimal
> CI-NEB prototype was run on the Müller-Brown benchmark and converged to the published saddle at
> (−0.822, 0.624), V = −40.67, to within distance 3×10⁻⁴ and energy 3×10⁻³ (fmax 0.006). All numbers
> below are from that grounding run.

---

## 0. Grounding (measured, pure numpy — no DFT/ML)

- Müller-Brown critical points confirmed by direct evaluation of the coded potential:
  minima (−0.558, 1.442), (0.623, 0.028), (−0.050, 0.467); saddles (−0.822, 0.624) V=−40.665 (the
  higher, path-limiting saddle) and (0.212, 0.293) V=−72.249.
- A minimal CI-NEB (improved-tangent + climbing image + FIRE optimizer, 17 images, linear initial
  band from min(−0.558,1.442) to min(0.623,0.028)) converged the climbing image to (−0.8220, 0.6243),
  V=−40.665 — matching the path-limiting saddle to distance 3×10⁻⁴, energy 3×10⁻³; fmax 0.0057.
- Confirms the algorithm finds the correct (highest-on-path) saddle to high precision. This is the
  code the milestone productionizes.

---

## 1. Components

### `atomistic_foundation/saddle/pes.py` — PES abstraction + analytic test potentials
- `PES` protocol: `energy(x: np.ndarray) -> float` and `gradient(x: np.ndarray) -> np.ndarray`, where
  `x` is a flat coordinate vector (shape `(d,)`). This is the ONLY coupling point; DFT and ML adapters
  (future milestones) implement the same protocol.
- `MullerBrown()` — the standard 2-D benchmark with an ANALYTIC gradient (not finite-difference).
  Parameters and known critical points documented in the module.
- `DoubleWell()` — a trivial 2-D potential `V = (x² − 1)² + y²` (analytic gradient) with minima at
  (±1, 0) and a single index-1 saddle at the origin (V = 1). Used for a fast, obvious NEB test:
  a band from (−1, 0) to (1, 0) must climb to the origin. (An `x² − y²` potential has no minima and
  cannot be NEB'd — hence a double well.)

### `atomistic_foundation/saddle/neb.py` — climbing-image NEB
- `NEBResult` (frozen dataclass): `band: np.ndarray` (shape `(n_images, d)`), `ts_index: int`,
  `ts_position: np.ndarray`, `ts_energy: float`, `fmax: float`, `converged: bool`, `iterations: int`.
- `cineb(pes: PES, r_start, r_end, *, n_images=17, k=1.0, fmax_tol=0.05, max_iter=4000,
  climb_after=200) -> NEBResult`:
  - Initialize the band as a linear interpolation between the two fixed endpoints.
  - Per iteration: improved tangent (Henkelman 2000), perpendicular true force + parallel spring
    force on regular images; on the current highest-energy interior image (after `climb_after`
    iterations) the full true force with its parallel component inverted (climbing image).
  - Integrate with FIRE; endpoints stay fixed.
  - `converged = max_interior_force_norm < fmax_tol`. The reported TS is the highest-energy interior
    image; `ts_*` fields are always populated, but a caller MUST check `converged` before trusting
    them.
- Deterministic (linear init, no RNG).

### Tests (all fast, pure numpy, real assertions)
- `tests/atomistic_foundation/test_saddle_pes.py`: analytic gradients match finite-difference at a few
  points (both potentials); Müller-Brown energies at the published saddle coordinates match the
  documented values; `DoubleWell` gradient is zero at the origin and at its minima (±1, 0).
- `tests/atomistic_foundation/test_saddle_neb.py`:
  - CI-NEB on Müller-Brown (min A → min B) converges (`converged is True`) and `ts_position` is within
    0.01 of the path-limiting saddle (−0.822, 0.624), `ts_energy` within 0.5 of −40.67.
  - CI-NEB on `DoubleWell` from (−1, 0) to (1, 0) converges (`converged is True`) to the origin
    within a tolerance (grounded: distance 0.0, V = 1.0, 201 iterations).
  - HONEST non-convergence: with `max_iter` tiny (e.g. 5), `converged is False` — the result does not
    claim convergence it did not reach.

---

## 2. Honest-reporting rules (binding)

- `converged` reflects the real force criterion (`fmax < fmax_tol`); it is NEVER hardcoded True and
  is set from the actual optimizer state. A TS estimate from a non-converged run is returned but
  flagged `converged=False`.
- Saddle-match assertions are against PUBLISHED Müller-Brown coordinates/energies, not values printed
  by our own run. (The grounding table was initially mis-paired; the spec/tests use the verified
  pairing: (−0.822, 0.624)↔−40.67, (0.212, 0.293)↔−72.25.)
- Analytic gradients are checked against finite differences — never assumed correct.
- If CI-NEB does NOT reach the known saddle within tolerance, that is a real failure to report, not a
  reason to loosen the tolerance.

---

## 3. Milestone & acceptance

**Accept:** `cineb` locates the Müller-Brown path-limiting saddle (−0.822, 0.624), V≈−40.67, to
`ts_position` within 0.01 and `converged is True`; converges to the origin on `DoubleWell`;
reports `converged is False` when starved of iterations. Analytic gradients match finite differences.
All tests fast (pure numpy) and in default CI (no `slow` marker needed). Existing suite stays green.

**Out of scope (deferred):** DFT-PES and ML-PES adapters implementing the `PES` protocol (next
milestone — this one proves the algorithm is correct against known answers first); other saddle
methods (dimer, eigenvector-following, P-RFO); real molecular reactions; automatic endpoint
(minima) finding; internal-coordinate NEB; Transition1x. This milestone delivers ONE correct,
analytic-validated, PES-decoupled CI-NEB.

---

## 4. Risks & caveats

- **2-D validation only:** the algorithm is dimension-agnostic (operates on flat vectors), but the
  analytic benchmarks are 2-D. Correctness on a known 2-D saddle validates the tangent/climb/FIRE
  logic; higher-dimensional molecular PESs are exercised in the next milestone via the adapter.
- **Single climbing image:** finds the highest-energy saddle along the band. Multi-saddle MEPs would
  need per-image climbing or path refinement — out of scope; the benchmark has a well-defined
  path-limiting saddle.
- **FIRE tuning:** the optimizer parameters were tuned in grounding to converge Müller-Brown in
  ~1–2k iterations; `max_iter=4000` leaves margin. The convergence test asserts the OUTCOME (saddle
  reached, converged True), not an iteration count, so it is robust to minor tuning.
- **Endpoints are inputs:** the caller supplies reactant/product minima; finding those minima is a
  separate concern (deferred). For the benchmark, published minima are used.
