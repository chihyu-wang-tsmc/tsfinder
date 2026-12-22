# SPEC-v2 M1: Strong-Correlation Gate + Real L3 Features — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make L3 electronic features real (currently zero-filled) and build a transparent, high-recall strong-correlation gate on top, reusing the `ts_finder` DFT engine.

**Architecture:** Two engine accessors — an unsmeared ground-state SCF (for per-atom spin population) and a finite-temperature Fermi-smeared SCF (for fractional-occupation / FOD signal). `pipeline/electronic.py` turns them into per-atom L3 scalars; `gate/detector.py` assesses strong correlation from the labeled SCF result + L3 via an OR-of-symptoms high-recall rule; `labeler.dft_label` emits real L3 instead of zeros.

**Tech Stack:** Python 3.12, uv, numpy, pyscf (CPU for CI; `pyscf.scf.addons.smearing_`). Reuses `ts_finder.method` (`CPUBackend._build`/`_attempt_mf`, `build_ladder`, `ScfResult.s_squared`/`homo_lumo_gap`), M0 `electronic_features` schema, `labeler`, `record`.

**Physics rationale (empirically verified during planning — all values reproduced on this pyscf):**
- Ground-state **RKS** 1-RDM occupations are exactly 2/0 → no closed-shell static-correlation signal. **Fermi smearing** (~5000 K) yields fractional occupations near frontier degeneracies, so FOD is nonzero exactly at static correlation. Verified: H₂ occ (2,0)→(1.68,0.32) from 0.74→2.4 Å; per-atom FOD 0.0→0.315.
- Smearing **washes out genuine open-shell spin polarization** (verified: smeared H atom collapses to a spin-symmetric ½/½ state, spin_pop→0). So **spin population must come from the UNSMEARED ground state** (verified: unsmeared H·→1.0, CH₃·→1.14 on C, closed-shell→0).
- The μ-free FOD per spin-orbital is exactly `min(occ, 1−occ)` (below-E_F holes = 1−occ, above-E_F electrons = occ) — no Fermi-level attribute needed (`smearing_` does not expose one cleanly here).

## Global Constraints

- Never bare `pip` — use `uv` (`uv run pytest …`).
- Python 3.12; tests under `tests/atomistic_foundation/` and `tests/ts_finder/`; CPU-only (no GPU). GPU electronic features deferred (CPU backend only in M1).
- **Honest reporting (binding):** the gate only ever *flags* — no code path substitutes a gate verdict for an MR label or claims to correct correlation. Every `GateVerdict` exposes the raw `signals` that fired (no hidden single score). L3 features come only from **converged** SCFs. The per-atom decomposition (Mulliken) of molecular FOD/spin is an approximation — documented in code. Record the FOD electronic temperature as provenance. Smeared FOD over-reads on open-shell frontier orbitals (a conservative, high-recall bias) — document it, don't hide it.
- Commit trailer (both lines):
  ```
  Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01Duay6GrJXiFaUoaShv5tEc
  ```

---

### Task 1: Engine accessors — `converged_mf` (ground state) + `smeared_mf` (finite-T)

**Files:**
- Modify: `ts_finder/method/backends.py`
- Test: `tests/ts_finder/test_mf_accessors.py`

**Interfaces:**
- Consumes: `CPUBackend._build`/`_attempt_mf`, `build_ladder(cfg.robustness)`, `pyscf.scf.addons.smearing_`.
- Produces on `CPUBackend`:
  - `converged_mf(species, cfg) -> mf` — walks the robustness ladder (same as `run_scf`), returns the first converged unsmeared pyscf `mf`; raises `RuntimeError` if the ladder is exhausted without convergence. Same deterministic solution that backs the labeled energy.
  - `smeared_mf(species, cfg, sigma=0.0158) -> mf` — a converged Fermi-smeared SCF (`sigma` in Hartree ≈ 5000 K); `mf.mo_occ` fractional. Raises `RuntimeError` on non-convergence. Distinct diagnostic calc.

- [ ] **Step 1: Write the failing tests**

```python
# tests/ts_finder/test_mf_accessors.py
import numpy as np, pytest
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig, RobustnessConfig
from ts_finder.method.backends import get_backend
from ts_finder.method.scf import run_scf


def _cfg():
    return MethodConfig(functional="pbe", basis="sto-3g", df=True)


def _h2(r):
    return Species(charge=0, atoms=(("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, r)), mult=1)


def _max_frac(mo_occ):
    occ = np.concatenate([np.ravel(o) for o in mo_occ]) if np.ndim(mo_occ) == 2 else np.ravel(mo_occ)
    return float(np.max(np.abs(occ - np.round(occ))))


def test_converged_mf_matches_run_scf_energy():
    be = get_backend("cpu")
    mf = be.converged_mf(_h2(0.74), _cfg())
    assert mf.converged
    assert float(mf.e_tot) == pytest.approx(run_scf(_h2(0.74), _cfg(), be).energy, abs=1e-8)


def test_converged_mf_raises_on_non_convergence():
    be = get_backend("cpu")
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True,
                       robustness=RobustnessConfig(max_cycle=1))
    with pytest.raises(RuntimeError):
        be.converged_mf(_h2(0.74), cfg)


def test_smeared_mf_gives_fractional_occupations_when_stretched():
    be = get_backend("cpu")
    eq = be.smeared_mf(_h2(0.74), _cfg())
    st = be.smeared_mf(_h2(2.4), _cfg())
    assert eq.converged and st.converged
    assert _max_frac(st.mo_occ) > _max_frac(eq.mo_occ) + 0.1   # eq ~integer, stretched ~fractional
```

- [ ] **Step 2: Run → FAIL** (`uv run pytest tests/ts_finder/test_mf_accessors.py -v` → AttributeError).

- [ ] **Step 3: Implement** — add to `CPUBackend` in `ts_finder/method/backends.py` (top import: `from .robustness import Strategy, build_ladder`):

```python
    def converged_mf(self, species, cfg):
        """First converged unsmeared mf from the robustness ladder (same solution as run_scf)."""
        if species.mult > 1 and cfg.uks is False:
            raise ValueError("INV-1: open-shell (mult>1) requires UKS, not RKS/RHF")
        for strat in build_ladder(cfg.robustness):
            mf = self._attempt_mf(species, cfg, strat)
            if mf.converged:
                return mf
        raise RuntimeError("converged_mf: SCF did not converge across the robustness ladder")

    def smeared_mf(self, species, cfg, sigma: float = 0.0158):
        """Finite-temperature (Fermi-smeared, ~5000 K) SCF -> fractional occupations for FOD.

        A DISTINCT diagnostic calc from the labeled energy; smearing makes occupations fractional
        near degeneracies, where static correlation lives. Raises if the smeared SCF fails.
        """
        from pyscf import dft
        from pyscf.scf.addons import smearing_
        mol = self._build(species, cfg)
        uks = cfg.uks if cfg.uks is not None else requires_uks(species.mult)
        mf = dft.UKS(mol) if uks else dft.RKS(mol)
        mf.xc = cfg.functional
        if cfg.df:
            mf = mf.density_fit(auxbasis=cfg.aux_basis)
        mf.max_cycle = cfg.robustness.max_cycle
        mf = smearing_(mf, sigma=sigma, method="fermi")
        mf.kernel()
        if not mf.converged:
            raise RuntimeError("smeared_mf: finite-T SCF did not converge")
        return mf
```

- [ ] **Step 4: Run → PASS** (3 passed). If the stretched-fractional gap is marginal, increase the stretch (2.4→3.0 Å) — do NOT weaken the assertion; the physics is verified.

- [ ] **Step 5: Commit**

```bash
git add ts_finder/method/backends.py tests/ts_finder/test_mf_accessors.py
git commit -m "feat(ts): converged_mf (ground state) + smeared_mf (finite-T) accessors"
```

---

### Task 2: `pipeline/electronic.py` — real per-atom L3 features

**Files:**
- Create: `atomistic_foundation/pipeline/electronic.py`
- Test: `tests/atomistic_foundation/test_electronic.py`

**Interfaces:**
- Consumes: `CPUBackend.converged_mf` + `smeared_mf` (Task 1); pyscf `mf` (`make_rdm1`, `get_ovlp`, `mo_occ`/`mo_coeff`, `mol.aoslice_by_atom`); `Species.mult`.
- Produces: `compute_l3(species, cfg, backend, sigma=0.0158) -> np.ndarray` shape `(n_atom, 3)`, columns `(fod, s_squared, no_occ_dev)` (schema order); `FOD_TEMPERATURE_K = 5000`. Raises `NotImplementedError` if the backend lacks the accessors (GPU deferred). Per-atom, rotation/permutation-invariant scalars.

**Feature definitions (μ-free, verified):** from the **smeared** mf, per spin-orbital `(occ∈[0,1], coeff)` with per-atom Mulliken weight `q_A` (`q=(S·c)*c`, sums to 1): `fod_A = Σ min(occ,1−occ)·q_A` (rigorous μ-free FOD), `no_occ_dev_A = Σ occ·(1−occ)·q_A` (a distinct smooth fractional-occupation measure). From the **unsmeared** `converged_mf` (only when `mult>1`; else 0 by construction): `s_squared_A = |Σ_μ∈A (ρ↑−ρ↓)_μ|` (Mulliken atomic spin population). RKS→UKS normalization for the smeared spin-orbital loop: RKS spatial orbital `i` → two spin-orbitals `occ = mo_occ[i]/2`, same `coeff`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/atomistic_foundation/test_electronic.py
import numpy as np, pytest
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.pipeline.electronic import compute_l3, FOD_TEMPERATURE_K


def _cfg():
    return MethodConfig(functional="pbe", basis="sto-3g", df=True)


def _h2(r):
    return Species(charge=0, atoms=(("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, r)), mult=1)


def test_l3_shape_and_finite():
    f = compute_l3(_h2(0.74), _cfg(), get_backend("cpu"))
    assert f.shape == (2, 3) and np.all(np.isfinite(f))


def test_stretched_bond_raises_fod():
    # Closed-shell singlet H2: FOD ~0 at equilibrium, rises when stretched (static correlation)
    # — the case ground-state RKS NO occupations would miss. (Verified: 0.0 -> ~0.315.)
    eq = compute_l3(_h2(0.74), _cfg(), get_backend("cpu"))
    st = compute_l3(_h2(2.4), _cfg(), get_backend("cpu"))
    assert np.max(eq[:, 0]) < 0.15
    assert np.max(st[:, 0]) > np.max(eq[:, 0]) + 0.2


def test_open_shell_has_spin_population():
    h = Species(charge=0, atoms=(("H", 0.0, 0.0, 0.0),), mult=2)   # doublet
    f = compute_l3(h, _cfg(), get_backend("cpu"))
    assert f[0, 1] > 0.8                     # ~1 unpaired electron (verified ~1.0), from UNSMEARED mf


def test_closed_shell_spin_pop_is_zero():
    f = compute_l3(_h2(0.74), _cfg(), get_backend("cpu"))
    assert np.max(np.abs(f[:, 1])) < 1e-9    # RKS closed shell: no unsmeared calc, spin ≡ 0


def test_rotation_invariant():
    a = compute_l3(_h2(0.9), _cfg(), get_backend("cpu"))
    rot = Species(charge=0, mult=1, atoms=(("H", 0.0, 0.0, 0.0), ("H", 0.9, 0.0, 0.0)))
    b = compute_l3(rot, _cfg(), get_backend("cpu"))
    assert np.allclose(np.sort(a, axis=0), np.sort(b, axis=0), atol=1e-4)


def test_provenance_constant():
    assert FOD_TEMPERATURE_K == 5000
```

- [ ] **Step 2: Run → FAIL** (ImportError).

- [ ] **Step 3: Implement `electronic.py`**

```python
"""Real per-atom L3 electronic features (spin population, FOD, fractional-occupation deviation).

Per-atom invariant scalars (rotation/permutation invariant) -> model node features that preserve
equivariance. Two SCFs: an unsmeared ground state for spin (smearing washes out open-shell spin,
so it must be unsmeared), and a finite-T Fermi-smeared calc for FOD/occ-deviation (ground-state
RKS occupations are 2/0 -> no closed-shell signal). Per-atom Mulliken decomposition is an
approximation; smeared FOD over-reads on open-shell frontier orbitals (conservative/high-recall).
Columns: (fod, s_squared, no_occ_dev), matching the ElectronicFeatures schema. Signals are
strong-correlation SYMPTOMS, not ground truth.
"""
from __future__ import annotations
import numpy as np

FOD_TEMPERATURE_K = 5000
_SIGMA_HARTREE = 0.0158           # ~ k_B * 5000 K


def _atom_owner(mol):
    owner = np.empty(mol.nao_nr(), dtype=int)
    for iat, sl in enumerate(mol.aoslice_by_atom()):
        owner[sl[2]:sl[3]] = iat
    return owner


def _spin_orbitals_smeared(mf):
    """Yield (occ in [0,1], coeff_vec) per spin-orbital for the smeared calc."""
    occ, coeff = mf.mo_occ, mf.mo_coeff
    if np.ndim(occ) == 2:                          # UKS: (2, nmo)
        for sp in (0, 1):
            for i in range(len(occ[sp])):
                yield float(occ[sp][i]), coeff[sp][:, i]
    else:                                          # RKS: mo_occ in [0,2] -> two spin-orbitals
        for i in range(len(occ)):
            f = float(occ[i]) / 2.0
            yield f, coeff[:, i]
            yield f, coeff[:, i]


def compute_l3(species, cfg, backend, sigma: float = _SIGMA_HARTREE) -> np.ndarray:
    if not (hasattr(backend, "smeared_mf") and hasattr(backend, "converged_mf")):
        raise NotImplementedError("compute_l3 needs converged_mf + smeared_mf (CPU only in M1)")
    n = len(species.atoms)

    # --- FOD + fractional-occupation deviation from the finite-T calc ---
    mf = backend.smeared_mf(species, cfg, sigma=sigma)
    mol = mf.mol
    owner = _atom_owner(mol)
    s = mf.get_ovlp()
    fod = np.zeros(n); no_occ_dev = np.zeros(n)
    for occ, c in _spin_orbitals_smeared(mf):
        q = (s @ c) * c
        atom_q = np.array([q[owner == iat].sum() for iat in range(n)])
        fod += min(occ, 1.0 - occ) * atom_q
        no_occ_dev += occ * (1.0 - occ) * atom_q

    # --- per-atom spin population from the UNSMEARED ground state (open-shell only) ---
    spin = np.zeros(n)
    if species.mult > 1:
        gmf = backend.converged_mf(species, cfg)
        gs = gmf.get_ovlp(); gowner = _atom_owner(gmf.mol)
        dm = gmf.make_rdm1()
        if np.ndim(dm) == 3:
            ao_spin = np.einsum("ij,ji->i", dm[0] - dm[1], gs)
            spin = np.array([abs(ao_spin[gowner == iat].sum()) for iat in range(n)])

    return np.stack([fod, spin, no_occ_dev], axis=1)
```

- [ ] **Step 4: Run → PASS.** `uv run pytest tests/atomistic_foundation/test_electronic.py -v`. Do NOT weaken assertions — if stretched FOD is marginal raise the stretch; if H spin_pop isn't ~1 the spin-density normalization is wrong (fix code, not test).

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/pipeline/electronic.py tests/atomistic_foundation/test_electronic.py
git commit -m "feat(af): real per-atom L3 (FOD + occ-deviation from finite-T; spin from ground state)"
```

---

### Task 3: `gate/detector.py` — strong-correlation gate + wire into labeler

**Files:**
- Create: `atomistic_foundation/gate/__init__.py`, `atomistic_foundation/gate/detector.py`
- Modify: `atomistic_foundation/pipeline/labeler.py` (dft_label emits real L3 instead of zeros)
- Test: `tests/atomistic_foundation/test_gate.py`

**Interfaces:**
- Consumes: `ScfResult` (`s_squared`, `homo_lumo_gap`) from the labeled SCF; L3 array `(n,3)` from `compute_l3`; `compute_l3` (in labeler).
- Produces: `GateThresholds` (frozen defaults), `GateVerdict(mr_recommended: bool, signals: dict, reason: str)` (frozen), `assess(scf_result, l3_features, thresholds=DEFAULT_THRESHOLDS) -> GateVerdict`. `labeler.dft_label` calls `compute_l3` for `electronic_feat`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/atomistic_foundation/test_gate.py
import numpy as np, pytest
from atomistic_foundation.gate.detector import assess, GateVerdict, DEFAULT_THRESHOLDS


class _Scf:                       # assess only reads these two fields
    def __init__(self, s_squared, homo_lumo_gap):
        self.s_squared = s_squared
        self.homo_lumo_gap = homo_lumo_gap


def _benign():
    return _Scf(0.0, 0.4), np.zeros((2, 3))                 # big gap (Ha), no FOD/dev


def _correlated():
    l3 = np.zeros((2, 3)); l3[:, 0] = 0.6                   # large FOD
    return _Scf(0.0, 0.02), l3                              # + tiny gap


def test_benign_not_flagged():
    v = assess(*_benign())
    assert isinstance(v, GateVerdict) and v.mr_recommended is False
    assert set(v.signals) == {"s2", "homo_lumo_gap", "max_fod", "max_no_occ_dev"}


def test_correlated_flagged():
    v = assess(*_correlated())
    assert v.mr_recommended is True and v.reason


def test_single_proxy_flip_flips_verdict():
    scf, l3 = _benign()
    v_gap = assess(_Scf(0.0, 0.01), l3)                     # only gap tiny
    l3b = l3.copy(); l3b[:, 0] = 0.6
    v_fod = assess(scf, l3b)                                # only FOD large
    assert v_gap.mr_recommended and v_fod.mr_recommended


def test_signals_are_exposed_numbers():
    v = assess(*_correlated())
    assert all(isinstance(x, float) for x in v.signals.values())
```

- [ ] **Step 2: Run → FAIL** (ImportError).

- [ ] **Step 3: Implement.** `atomistic_foundation/gate/__init__.py` (empty). `atomistic_foundation/gate/detector.py`:

```python
"""Strong-correlation gate: detects (never corrects), high recall, transparent signals.

OR-of-symptoms over cheap proxies (FOD, small HOMO-LUMO gap, ⟨S²⟩ contamination, fractional-
occupation deviation). Any single symptom over threshold recommends an MR reference. Tuned for
recall, not precision: a false 'MR-needed' wastes a label; a false 'DFT-fine' teaches a wrong
barrier. Thresholds are DEFAULTS, not calibrated decisions (calibration needs a labeled MR set).
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class GateThresholds:
    s2: float = 0.1                # ⟨S²⟩ contamination above this (open-shell; ideal-S(S+1) later)
    homo_lumo_gap: float = 0.037   # Hartree (~1 eV); below this => small-gap warning
    max_fod: float = 0.1           # per-atom FOD above this
    max_no_occ_dev: float = 0.1    # fractional-occupation deviation above this


DEFAULT_THRESHOLDS = GateThresholds()


@dataclass(frozen=True)
class GateVerdict:
    mr_recommended: bool
    signals: dict
    reason: str


def assess(scf_result, l3_features, thresholds: GateThresholds = DEFAULT_THRESHOLDS) -> GateVerdict:
    import numpy as np
    l3 = np.asarray(l3_features, dtype=float)
    signals = {
        "s2": float(getattr(scf_result, "s_squared", 0.0)),
        "homo_lumo_gap": float(getattr(scf_result, "homo_lumo_gap", 0.0)),
        "max_fod": float(np.max(l3[:, 0])) if l3.size else 0.0,
        "max_no_occ_dev": float(np.max(l3[:, 2])) if l3.size else 0.0,
    }
    fired = []
    if signals["s2"] > thresholds.s2:
        fired.append("s2_contamination")
    if 0.0 < signals["homo_lumo_gap"] < thresholds.homo_lumo_gap:
        fired.append("small_homo_lumo_gap")
    if signals["max_fod"] > thresholds.max_fod:
        fired.append("fod")
    if signals["max_no_occ_dev"] > thresholds.max_no_occ_dev:
        fired.append("no_occ_dev")
    reason = "MR recommended: " + ", ".join(fired) if fired else "DFT trustworthy (no symptom fired)"
    return GateVerdict(mr_recommended=bool(fired), signals=signals, reason=reason)
```

  Then wire `labeler.dft_label` — replace the zero-fill (`electronic_feat=np.zeros((species.n_atom, 3))`) with a real call (add `from .electronic import compute_l3` at the top of `labeler.py`):

```python
    l3 = compute_l3(species, cfg, backend)
    return Record(atoms=species.atoms, element_desc=_element_desc(species),
                  electronic_feat=l3,
                  energy=res.energy, forces=-np.asarray(grad), curvature=None,
                  level=f"{cfg.functional}/{cfg.basis}", origin=origin, tags=tuple(tags),
                  active_space=None)
```

- [ ] **Step 4: Run → PASS.** Gate tests: `uv run pytest tests/atomistic_foundation/test_gate.py -v`. Then the full af + touched ts_finder tests to confirm the labeler rewrite + accessors don't regress and L3 is now real:
  `uv run pytest tests/atomistic_foundation/ tests/ts_finder/test_mf_accessors.py -v`
  (dataset/labeler tests now run extra SCFs per label — they must still pass; the added cost is expected.)

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/gate/ atomistic_foundation/pipeline/labeler.py tests/atomistic_foundation/test_gate.py
git commit -m "feat(af): strong-correlation gate (high-recall, transparent) + real L3 in dft_label"
```

---

## Self-Review

**Spec coverage:** real per-atom L3 (`compute_l3`: FOD + occ-deviation from finite-T, spin from ground state) → Task 2, fed by the two engine accessors → Task 1; gate detector (`assess`/`GateVerdict`, OR-of-symptoms high recall, exposed signals) → Task 3; close the zero-fill in `dft_label` → Task 3; benign≈0 vs correlated>0 direction + rotation-invariance → Task 2 tests; gate benign→no-MR / correlated→MR + single-proxy-flip → Task 3 tests; FOD provenance (`FOD_TEMPERATURE_K`) → Task 2. ✓

**Physics correctness (verified during planning, values reproduced on this pyscf):** ground-state RKS 2/0 occupations → no closed-shell signal, so FOD comes from finite-T smearing (H₂ FOD 0.0→0.315 on stretch); smearing washes out open-shell spin, so spin comes from the unsmeared ground state (H·→1.0, CH₃·→1.14 on C, closed-shell→0); μ-free FOD = `min(occ,1−occ)` (no Fermi-level attribute needed).

**Deferred (documented, out of M1 scope):** GPU electronic features (`compute_l3` raises NotImplementedError without the accessors); AVAS auto-active-space + barrier-vs-active-space stability (MR-engine hardening); rigorous open-shell ⟨S²⟩ deviation (M1 gate uses raw `ScfResult.s_squared`; ideal-S(S+1) subtraction deferred to calibration); wiring gate-triage into `build_dataset`; threshold *calibration* against MR labels; the single-converged-mf reuse optimization (see cost note).

**Placeholder scan:** none — complete code + concrete pyscf calls (`smearing_`, `mo_occ`/`mo_coeff`, `make_rdm1`, `aoslice_by_atom`) all exercised during planning. Test physics is standard and empirically confirmed.

**Type consistency:** `converged_mf(species, cfg) -> mf` + `smeared_mf(species, cfg, sigma) -> mf` (Task 1) consumed by `compute_l3(species, cfg, backend, sigma) -> (n,3)` (Task 2) consumed by `assess(scf_result, l3, thresholds)` and `dft_label` (Task 3); `(fod, s_squared, no_occ_dev)` column order matches the schema throughout. ✓

**Cost note (surface to reviewer):** `dft_label` now runs `run_scf` (energy) + `compute_gradient` (forces) + `smeared_mf` (+ `converged_mf` only for open-shell) per label — 3–4 SCFs. Acceptable for M1 correctness; single-converged-mf reuse is a known deferred efficiency (same class as the existing energy/gradient double-solve).
