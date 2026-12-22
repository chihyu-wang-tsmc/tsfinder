# Design — combined energy+gradient primitive + cached DFT PES

Python 3.12, `uv`, same repo. Follows the DFT-PES-adapter milestone (master `5ef1c95`). **This makes
DFT-driven CI-NEB tractable enough to attempt a real reaction TS: one SCF yields BOTH energy and
gradient, and a geometry cache stops the NEB from re-solving the same image (and the fixed endpoints)
every iteration. The infrastructure is CI-tested here; the actual ~1–2 h reaction run is a recorded
result, not a CI test.**

> **Why (grounded, not speculative):** the current `DFTPES` runs an independent SCF for `energy` and
> for `gradient`, and CI-NEB re-evaluates every image each iteration. Measured on HCN→HNC: ~4.9 s/SCF,
> ~5.2 SCF/iter over a 7-image band; 40 iterations = 208 solves = 1016 s and still not converged
> (fmax 0.35, target 0.05) — full convergence extrapolates to ~1–2 h. A combined energy+gradient
> primitive was prototyped: it matched separate `run_scf`+`compute_gradient` to dE=0, dG=2.9×10⁻¹⁴,
> and with a geometry cache the band stayed sane (bent TS, |y|=0.84, no coalescence). This milestone
> productionizes that primitive + cache.

---

## 0. Grounding (measured on this stack)

- `energy_and_gradient` prototype (one ladder-walked mf → `mf.e_tot` + `nuc_grad_method().kernel()`)
  vs separate `run_scf`+`compute_gradient` at HCN: dE 0.0, dG 2.9×10⁻¹⁴. Identical (same mf).
- Cached NEB on HCN→HNC: endpoints solved once (cached), interior images ~5 solves/iter; band did NOT
  coalesce (TS H off-axis |y|=0.84), barrier O(3 eV) — sane order (not the 42 eV of naive
  interpolation), still converging at cutoff. Confirms the cache is correct and the approach is sound.
- Cost reality: full DFT-NEB convergence ≈ 1–2 h per reaction → too slow for CI; the real TS is a
  recorded result, the infrastructure is what CI covers.

---

## 1. Components

### `ts_finder/method/gradient.py` — combined primitive (refactor + add)
- Extract `_converged_mf(species, cfg, backend)` — the existing ladder-walk that returns the first
  converged `mf` (raising `RuntimeError` if none converge). `compute_gradient` is rewritten to use it
  (behavior unchanged — existing gradient tests stay green).
- Add `energy_and_gradient(species, cfg, backend) -> tuple[float, np.ndarray]`: one `_converged_mf`
  solve → `(float(mf.e_tot), nuclear gradient (n,3) Ha/Bohr)`. Raises on non-convergence (same honest
  contract as `compute_gradient`). This is the primitive a saddle search wants: energy and its
  consistent gradient from a single solve.

### `atomistic_foundation/saddle/dft_pes.py` — `CachedDFTPES` (add)
- `CachedDFTPES(DFTPES)` — subclasses `DFTPES` for the same identity/`_species`, overriding `energy`
  and `gradient` to go through a shared cache. Keyed by `x.tobytes()`; each miss runs ONE
  `energy_and_gradient` and stores `(energy_Ha, gradient_flat_Ha/Å)`; hits return without solving.
  Bounded LRU (`max_cache`, default 256) so a long NEB doesn't grow memory unbounded. A public
  `scf_solves` counter records real solves (for tests and honest cost reporting).
- Because CI-NEB evaluates `energy(x)` for all images then `gradient(x)` for interior images at the
  SAME geometries within an iteration, and the endpoints never move, the cache turns ~2·n_images
  solves/iter into ~(n_images−2) solves/iter.
- Non-convergence still raises (inherited from `energy_and_gradient`) — the cache never stores or
  returns a fabricated value.

### Tests
- **Fast (cache logic, no DFT):** monkeypatch `energy_and_gradient` with a counting stub; assert
  `energy(x)` then `gradient(x)` at the same `x` triggers exactly ONE solve; a different `x` a second;
  re-querying the first `x` is a cache hit (no new solve); returned energy/gradient equal the stub's.
- **Slow (real DFT):** `energy_and_gradient` matches `run_scf().energy` and `compute_gradient()` at a
  molecule (dE, dG within tight tol — grounded 0.0 / 2.9×10⁻¹⁴); `CachedDFTPES.gradient` equals
  `DFTPES.gradient` at a geometry (cache path consistent with the validated uncached path).

### Recorded result (NOT a CI test)
- `docs/results/2026-07-10-hcn-hnc-first-ts.md` — produced by a one-off background run of CI-NEB on
  HCN→HNC with `CachedDFTPES` to convergence (or a documented iteration cap): the converged TS
  geometry, energy, fmax, bent-vs-collinear confirmation, barrier, wall-clock and SCF count. Honest
  about tolerance reached and endpoint treatment. This is the first real-molecule TS the pipeline
  produces — reported as a computation, not asserted in CI.

---

## 2. Honest-reporting rules (binding)

- `energy_and_gradient` returns energy and gradient from the SAME converged `mf` (never a second
  re-solve); it raises on non-convergence exactly like `compute_gradient` — no fabricated values.
- The cache is a pure memo: a cached value must be byte-identical to what an uncached solve returns
  (the slow test asserts `CachedDFTPES.gradient == DFTPES.gradient`). The `scf_solves` counter reports
  the REAL number of solves — used to prove cache hits actually avoid work, and to report cost
  honestly.
- The refactor must not change `compute_gradient`'s observable behavior — the existing gradient tests
  (shape/finite, refuses-unconverged, computed-from-converged-mf) stay green unmodified.
- The recorded HCN→HNC result states the exact fmax reached, whether endpoints were relaxed, and the
  SCF/wall-clock cost. If it does not fully converge in the allotted budget, that is reported as-is —
  a partial result honestly labeled, never dressed up as a converged TS.

---

## 3. Milestone & acceptance

**Accept:** `energy_and_gradient` returns matching energy+gradient from one solve (slow test: dG ≲
1×10⁻⁶ vs `compute_gradient`); `compute_gradient` unchanged (existing tests green); `CachedDFTPES`
returns values identical to `DFTPES` and its `scf_solves` counter proves energy+gradient at one
geometry costs ONE solve and repeat queries cost zero (fast test). A recorded HCN→HNC TS result doc is
produced from a real run. Fast CI stays green; heavy DFT tests `slow`-marked.

**Out of scope (deferred):** the ML-PES adapter and the L3 per-geometry-SCF dependence (the real
speed unlock — separate milestone); endpoint minimization / internal coordinates; GPU gradients;
parallel/batched image evaluation; making the HCN→HNC run a CI test (too slow).

---

## 4. Risks & caveats

- **Cache key is exact bytes:** two geometries differing by floating-point noise are distinct keys —
  correct (no false hits), and NEB reuses exact arrays within an iteration so hits land. Not a
  correctness risk; at worst a missed hit.
- **Memory bound:** the LRU cap (256) is far above one NEB iteration's working set (n_images) so it
  never evicts a still-needed image, while bounding total memory over a long run.
- **Real TS may not fully converge in budget:** NEB can plateau; the result doc reports the actual
  fmax honestly rather than forcing a "converged" label. Endpoints are not relaxed minima in the first
  run (no minimizer yet), so the reported barrier is against the given endpoints and labeled as such.
- **The primitive halves cost, not orders of magnitude:** this makes ONE reaction tractable as a
  recorded run; it does NOT make DFT-NEB cheap enough for scale. That remains the ML-PES/L3 milestone.
