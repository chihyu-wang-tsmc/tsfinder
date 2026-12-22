# Design — GPU gradient path + D3 dispersion (vendor-level PES)

Python 3.12, `uv`, same repo. Follows M18 (master `3bb8097`). **Wires the gradient/labeling path
through the GPU backend and adds D3 dispersion, so the whole saddle toolbox (DFTPES → minimize /
cineb / refine / classify) runs at the vendor-relevant level B3LYP-D3/def2-TZVP at vendor-relevant
sizes. Today `gradient._converged_mf` is CPU-only (raises NotImplementedError for other backends).**

> **Why (grounded, not speculative):** the confirmed 8-reaction vendor benchmark peaks at 26–33
> atoms. Cost probe (26-atom TMS-silanol + carbosilane complex): GPU b3lyp/def2-tzvp = **7.3 s SCF +
> 8.2 s gradient** (560 bf) — as cheap as the toy level, while CPU takes 64+22 s. D3 probe (SiH3Cl,
> b3lyp/def2-tzvp): `mf.disp='d3bj'` works on BOTH backends, adds ~0 cost, contributes −0.0056 Ha;
> CPU↔GPU agreement dE 3.6e-11 Ha, max|dG| 1.2e-6 Ha/Bohr. The only blocker is plumbing.

## Components

### `ts_finder/method/config.py` — `MethodConfig.disp`
- New field `disp: str | None = None` (defaulted → zero behavior change for every existing caller).
  `"d3bj"` selects Grimme D3(BJ) via pyscf/gpu4pyscf `mf.disp`.

### `ts_finder/method/backends.py` (CPU) — honor `cfg.disp`
- `_attempt_mf`: after xc/df setup, `if cfg.disp: mf.disp = cfg.disp`. Nothing else changes.

### `ts_finder/method/backends_gpu.py` — extract `_attempt_mf`, honor `cfg.disp`
- Extract the mf-construction from `attempt_scf` into `GPUBackend._attempt_mf(species, cfg,
  strategy)` mirroring the CPU backend (incl. the soscf wiring and the newton-unavailable guard —
  which now returns `None` instead of an ScfResult; `attempt_scf` maps `None` → the honest
  unconverged ScfResult exactly as today). `attempt_scf` behavior is unchanged (same results, same
  honesty); it just builds through `_attempt_mf`.

### `ts_finder/method/gradient.py` — backend-agnostic
- `_converged_mf`: drop the cpu-only guard; walk the ladder via `backend._attempt_mf` (both backends
  provide it now); skip `None` mfs (a rung unavailable on this backend) as non-converged rungs.
- `compute_gradient` / `energy_and_gradient`: convert the gradient with
  `g = g.get() if hasattr(g, "get") else g` before `np.asarray` (gpu4pyscf returns CuPy arrays).
- `DFTPES`/`CachedDFTPES` then work on GPU with no change (they call these functions).

## Tests
- **Fast (no GPU dependency):** `MethodConfig().disp is None` (default pinned — no silent change);
  `MethodConfig(disp="d3bj")` roundtrips.
- **GPU-gated (in `tests/ts_finder/test_gpu_method.py`, `pytest.importorskip("gpu4pyscf")`, same
  convention as the existing GPU tests):**
  1. `energy_and_gradient(species, cfg(b3lyp, def2-tzvp, disp="d3bj"), gpu)` on SiH3Cl returns
     finite energy and a (5,3) numpy gradient.
  2. **Cross-backend consistency (the correctness check, not just "it runs"):** CPU vs GPU at
     b3lyp-d3/def2-tzvp on the same geometry agree to |dE| < 1e-8 Ha and max|dG| < 1e-4 Ha/Bohr
     (grounded: 3.6e-11 / 1.2e-6 — three orders of margin).
  3. D3 changes the energy: `disp="d3bj"` vs `disp=None` differ by > 1e-3 Ha on GPU (pins that the
     flag actually reaches the solver; grounded −0.0056).
- Existing CPU suite green (disp defaults to None everywhere).

## Honest-reporting rules (binding)
- The consistency test compares real numbers across backends — tolerances come from the grounded
  margins, never widened to pass.
- The GPU soscf-unavailable guard keeps returning honestly-unconverged; `_converged_mf` treats a
  `None` mf as a failed rung, never a masked success.

## Acceptance
`energy_and_gradient` works on the GPU backend at b3lyp-d3/def2-tzvp (finite, numpy, correct shape);
CPU↔GPU agreement within grounded tolerances; D3 reaches the solver on both backends;
`MethodConfig.disp` defaults None with the existing suite green.

## Out of scope (deferred)
GPU Hessians (the refiner still finite-differences gradients — now GPU-priced); Bofill/quasi-Newton
Hessian updates; wiring `disp` into reference_energies consumers beyond what flows automatically;
performance tuning beyond what gpu4pyscf gives for free.
