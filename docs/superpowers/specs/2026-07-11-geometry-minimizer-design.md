# Design — FIRE geometry minimizer (relax a geometry to a real minimum on any PES)

Python 3.12, `uv`, same repo. Follows the ML-PES adapter milestone (master `228c5cf` + the first-ML-TS
result doc). **This adds a single-geometry FIRE optimizer that relaxes a molecular geometry downhill on
the `PES` protocol until the max per-atom force is below tolerance — the missing piece that blocked the
first ML-TS attempt (its endpoints were not minima). It reuses the FIRE machinery already validated
inside CI-NEB, stripped to a single point (no band, no spring, no tangent).**

> **Why (grounded, not speculative):** the first-ML-TS negative result had three root causes; one was
> "endpoints are not minima" (the HNC guess had DFT `fmax` 1.39 — NEB holds endpoints fixed, so the
> band was anchored at a non-stationary point). There was no geometry minimizer. Grounding settled it:
> a FIRE minimizer on the DFT PES relaxes both a near-minimum (HCN, fmax 0.283 → **0.024**, 28 SCFs)
> and the bad HNC guess (fmax 1.390 → **0.022**, 42 SCFs) to real minima, cheaply (~4.4 s/SCF,
> ~3–6 min/geometry). The relaxed HNC guess became a genuine HNC minimum (H migrated to N: N-H 1.06,
> C-N 1.23, C-H 2.28 Å). The optimizer is the same FIRE as CI-NEB, on one point.

---

## 0. Grounding (measured on this stack)

- **FIRE minimizer relaxes non-stationary geometries to real minima:** on `CachedDFTPES` (pbe/sto-3g/RI),
  HCN 0.283 → 0.024 Ha/Å (28 iters/SCFs); bad HNC guess 1.390 → 0.022 Ha/Å (42 iters/SCFs). Both hit
  the `fmax < 0.03` criterion; total 372 s. `scf_solves == iters` (one solve per step, via
  `CachedDFTPES`). Translation/rotation DOF did not drift (their gradient is zero), so no projection was
  needed.

---

## 1. Components

### `atomistic_foundation/saddle/minimize.py` — `fire_minimize` + `MinimizeResult`
- `MinimizeResult` (frozen dataclass): `x` (d,) relaxed flat coordinate vector, `energy` (float, Ha at
  the relaxed geometry), `fmax` (float, max per-atom force norm at the reported state), `converged`
  (bool — `fmax < fmax_tol`, NEVER hardcoded), `iterations` (int).
- `fire_minimize(pes, x0, *, fmax_tol=0.05, max_iter=500, dt0=0.1, dtmax=0.3) -> MinimizeResult`:
  FIRE on a single geometry. `pes` is any `PES` (energy + gradient); `x0` is a flat (3n,) Ångström
  vector (same convention as `DFTPES`/`MLPES`/`cineb`). All Cartesian DOF are free.
  - Force `F = -pes.gradient(x)` (Ha/Å). `fmax = max_atom ‖F_atom‖` where forces reshape to (n, 3).
  - Standard FIRE integration, identical constants to the CI-NEB optimizer
    (`a_start=0.1, f_inc=1.1, f_dec=0.5, f_a=0.99, Np>5` before `dt` grows; `P = F·vel`; on `P<=0`
    zero the velocity, reset `dt` and `a`). Endpoints are NOT special — every atom moves.
  - Convergence checked at the TOP of the loop (before the first step): return immediately if `x0` is
    already relaxed. `converged = bool(fmax < fmax_tol)`.
  - `energy` in the result is `pes.energy(x)` at the final geometry (one extra evaluation; on
    `CachedDFTPES` it is a cache hit — the gradient step already solved that geometry).
  - Raises `ValueError` if `x0` is not 1-D or its length is not a multiple of 3.

### Tests
- **Fast (in default CI, no DFT) — `tests/atomistic_foundation/test_saddle_minimize.py`:**
  A test-local single-"atom" analytic PES makes the molecular fmax convention valid without DFT:
  `_OneAtomWell` with `V(x,y,z) = (x²−1)² + y² + z²`, gradient `(4x(x²−1), 2y, 2z)`, minimum at
  (1, 0, 0); it exposes `energy(x)`/`gradient(x)` on a flat (3,) vector, structurally a `PES`. Using a
  length-3 PES (not the 2-D `DoubleWell`) keeps the reshape to (n, 3) = (1, 3) valid and one fmax
  definition across analytic and molecular use.
  1. **Relaxes to a known analytic minimum:** on `_OneAtomWell`, start from a perturbed point
     (e.g. (0.7, 0.3, −0.2)) and assert the result converges to (1, 0, 0) within 1e-3, `fmax < fmax_tol`,
     `converged is True`, and `energy ≈ 0` (the well's minimum value). Validates downhill dynamics, the
     fmax criterion, and the reported energy.
  2. **Already-converged input returns immediately:** starting exactly at the minimum (1, 0, 0) yields
     `converged is True`, `iterations == 1` (the top-of-loop check fires before any step), and `x`
     unchanged. Pins the early-exit contract.
  3. **Gradient/shape contract:** a non-1-D `x0`, or one whose length is not a multiple of 3, raises
     `ValueError`.
- **Slow (`@pytest.mark.slow`, not in default CI) — same file:** the grounded DFT relaxation as a
  regression: `CachedDFTPES` HCN and the bad HNC guess each relax to `fmax < 0.05`; assert `converged`
  and that the HNC guess's geometry actually moved (start fmax > 1.0, end < 0.05). Keeps the real-PES
  behavior pinned without burdening default CI.

---

## 2. Honest-reporting rules (binding)

- `converged` is `fmax < fmax_tol`, computed from the real force — never hardcoded, never loosened to
  make a test pass. A non-converging case reports `converged is False` honestly (a real finding, like
  the DFT-NEB unconverged result).
- The minimizer finds a LOCAL minimum (or, in principle, any stationary point FIRE settles into); it
  does NOT claim to find the global minimum or the "right" tautomer. Tests assert convergence to the
  basin the initial guess falls into, never a global-minimum claim.
- FIRE is first-order: it converges to a minimum, not a saddle (climbing is CI-NEB's job). The two share
  the FIRE core but solve different problems; the docstring states this so the minimizer is not misused
  as a TS finder.

---

## 3. Milestone & acceptance

**Accept:** `fire_minimize` relaxes a geometry on any `PES` to `fmax < fmax_tol` and returns a
`MinimizeResult` with an honest `converged` flag; the fast analytic tests (converge to a known minimum,
early-exit on an already-relaxed input, input validation) pass and run in default CI; the slow DFT
regression relaxes the grounded HCN and bad-HNC cases to `fmax < 0.05`. Existing suite stays green.

**Out of scope (deferred):** second-order / Newton or L-BFGS optimizers; constrained or internal-
coordinate optimization; automatic global-minimum / conformer search; and the end-to-end
"relax endpoints → build a physical reaction dataset → train a higher-capacity model → find a
DFT-verified TS" pipeline (the next milestone, which this unblocks but does not implement).

---

## 4. Risks & caveats

- **Local, not global:** FIRE settles into the nearest basin. A bad initial guess relaxes to the wrong
  minimum. This is expected and documented; endpoint relaxation for NEB wants the nearest reactant/
  product basin anyway, so local relaxation is the correct tool here.
- **First-order only:** converges to minima, not saddles. Not a TS finder; that is CI-NEB. Stated in the
  docstring to prevent misuse.
- **fmax convention:** defined as max per-atom (3-vector) force norm, matching the molecular
  reshape (n, 3) and the ASE convention. The analytic fast tests adopt the same convention via a
  length-3 single-"atom" test PES (`_OneAtomWell`). One definition everywhere.
- **DFT cost is real but bounded:** ~30–40 SCFs per relaxation here (~3–6 min). Cheaper than an NEB, and
  the whole point is to pay it ONCE per endpoint before building a dataset, not per NEB image per step.
- **No line search:** FIRE's adaptive timestep can overshoot on stiff surfaces; `dtmax` bounds it. If a
  real reaction geometry fails to converge in `max_iter`, that is reported honestly (converged False),
  not masked — a signal to tune `dt0`/`dtmax` or the tolerance, investigated then, not pre-optimized now.
