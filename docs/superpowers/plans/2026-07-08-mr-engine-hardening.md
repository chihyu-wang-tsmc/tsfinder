# SPEC-v2 M2: MR-engine hardening (AVAS + stability) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `mr_label` self-selecting and auditable: AVAS auto-active-space + a cheap always-on selection-stability proxy + an opt-in rigorous barrier-vs-active-space check, all reusing pyscf.

**Architecture:** `mr/active_space.py` wraps `pyscf.mcscf.avas.AVAS` to pick `(n_elec, n_orb)` from target valence AOs and reports a `boundary_margin` selection-stability signal (cheap, from AVAS projection weights). `mr/stability.py` provides the expensive, opt-in barrier-vs-space recomputation. `mr_label` gains `ao_labels` to auto-select and records the space + margin.

**Tech Stack:** Python 3.12, uv, numpy, pyscf (`mcscf.avas`, `mcscf.CASSCF`, `mrpt.NEVPT`). CPU-only CI; heavy MR marked `slow`.

## Global Constraints

- Never bare `pip` — use `uv`.
- Python 3.12; tests under `tests/atomistic_foundation/`. The `slow` marker exists in `pyproject.toml` (`markers = ["slow: long real-QM integration runs"]`) — mark every test that runs CASSCF+NEVPT2 more than once, or at an active space larger than CAS(2,2), as `@pytest.mark.slow`. The default CI run is `-m "not slow"`.
- **Cost reality (measured):** CASSCF(6,6)+NEVPT2 ≈ 42 s. Keep non-slow tests at CAS(2,2)/H₂-scale (sub-few-seconds). NEVER put a multi-NEVPT2 test in the default suite.
- **Honest reporting (binding):** a shaky MR reference must be *labeled* shaky — `boundary_margin` always recorded; `StabilityReport.stable=False` when the swing exceeds tol. `mr_label` keeps refusing to emit without an active-space source (`active_space` or `ao_labels`); no guessed default active space or `ao_labels`. Convergence guards (non-converged HF/CASSCF raise) preserved. `boundary_margin` is documented as a *selection*-stability proxy, NOT a barrier-stability guarantee.
- Commit trailer (both lines):
  ```
  Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01Duay6GrJXiFaUoaShv5tEc
  ```

---

### Task 1: `mr/active_space.py` — AVAS auto-selection + boundary_margin

**Files:**
- Create: `atomistic_foundation/mr/__init__.py` (empty), `atomistic_foundation/mr/active_space.py`
- Test: `tests/atomistic_foundation/test_active_space.py`

**Interfaces:**
- Consumes: a converged pyscf `mf`; `pyscf.mcscf.avas.AVAS(mf, ao_labels)` → after `.kernel()` exposes `.ncas`, `.nelecas`, `.occ_weights`, `.vir_weights`, `.threshold` (verified on this pyscf).
- Produces: frozen `ActiveSpace(n_elec, n_orb: int, ao_labels: tuple, threshold: float, boundary_margin: float)`; `select_active_space(mf, ao_labels: list[str], threshold: float = 0.2) -> ActiveSpace`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/atomistic_foundation/test_active_space.py
import numpy as np, pytest
from pyscf import gto, scf
from atomistic_foundation.mr.active_space import select_active_space, ActiveSpace


def _n2_mf():
    mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="sto-3g", verbose=0)
    return scf.RHF(mol).run()


def test_select_active_space_picks_valence():
    sp = select_active_space(_n2_mf(), ["N 2p"])
    assert isinstance(sp, ActiveSpace)
    assert sp.n_orb > 0 and int(sp.n_orb) == sp.n_orb
    assert sp.ao_labels == ("N 2p",) and sp.threshold == 0.2


def test_boundary_margin_is_distance_to_threshold():
    # N2/sto-3g "N 2p" has a virtual projection weight (~0.228) sitting just above threshold 0.2,
    # so the selection is marginal -> small boundary_margin. It must equal min|weight - threshold|.
    sp = select_active_space(_n2_mf(), ["N 2p"], threshold=0.2)
    assert 0.0 <= sp.boundary_margin < 0.1     # marginal selection (the 0.228 orbital)


def test_boundary_margin_larger_when_clean():
    # A threshold far from every weight makes the selection unambiguous -> larger margin.
    mf = _n2_mf()
    marginal = select_active_space(mf, ["N 2p"], threshold=0.2).boundary_margin
    clean = select_active_space(mf, ["N 2p"], threshold=0.5).boundary_margin
    assert clean > marginal
```

- [ ] **Step 2: Run → FAIL** (`uv run pytest tests/atomistic_foundation/test_active_space.py -v` → ImportError).

- [ ] **Step 3: Implement** — `atomistic_foundation/mr/__init__.py` (empty); `atomistic_foundation/mr/active_space.py`:

```python
"""AVAS auto-active-space selection + a cheap selection-stability proxy (boundary_margin).

AVAS reduces the active-space choice to "which valence AOs matter" (ao_labels). boundary_margin is
the smallest distance of any orbital's target-projection weight from the AVAS threshold: a small
margin means an orbital sits right at the inclusion boundary, so the space is unstable to the
threshold choice. This is a SELECTION-stability proxy, not a barrier-vs-space guarantee (see
mr/stability.py for the rigorous, expensive check).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ActiveSpace:
    n_elec: object            # int (closed shell) or (na, nb) tuple (open shell), as AVAS returns
    n_orb: int
    ao_labels: tuple
    threshold: float
    boundary_margin: float    # min|projection weight - threshold|; small => ambiguous selection


def select_active_space(mf, ao_labels, threshold: float = 0.2) -> ActiveSpace:
    from pyscf.mcscf import avas
    a = avas.AVAS(mf, list(ao_labels))
    a.threshold = threshold
    ncas, nelecas, _ = a.kernel()
    weights = np.concatenate([np.ravel(a.occ_weights), np.ravel(a.vir_weights)])
    margin = float(np.min(np.abs(weights - a.threshold))) if weights.size else 0.0
    return ActiveSpace(n_elec=nelecas, n_orb=int(ncas), ao_labels=tuple(ao_labels),
                       threshold=float(a.threshold), boundary_margin=margin)
```

- [ ] **Step 4: Run → PASS** (3 passed). If AVAS's attribute names differ on the installed pyscf, adjust to the real names (the design verified `.ncas/.nelecas/.occ_weights/.vir_weights/.threshold`); do NOT fabricate a margin — it must come from real projection weights.

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/mr/__init__.py atomistic_foundation/mr/active_space.py tests/atomistic_foundation/test_active_space.py
git commit -m "feat(af): AVAS auto-active-space + boundary_margin selection-stability proxy"
```

---

### Task 2: `mr/stability.py` — opt-in barrier-vs-active-space check (expensive, slow)

**Files:**
- Create: `atomistic_foundation/mr/stability.py`
- Test: `tests/atomistic_foundation/test_stability.py`

**Interfaces:**
- Consumes: a converged `mf`; `ActiveSpace` (Task 1); `pyscf.mcscf.CASSCF`, `pyscf.mrpt.NEVPT`.
- Produces: frozen `StabilityReport(energies: dict, max_swing: float, stable: bool)`; `active_space_stability(mf, base: ActiveSpace, deltas=(1,), tol: float = 2e-3) -> StabilityReport` — runs CASSCF→NEVPT2 at `(n_orb, n_elec)` and at `(n_orb + d, n_elec)` for each `d` in `deltas` (skipping any that exceed the available orbitals), keyed by `n_orb`; `max_swing` = max energy spread; `stable = max_swing < tol`.

- [ ] **Step 1: Write the failing test** (slow — real multi-NEVPT2)

```python
# tests/atomistic_foundation/test_stability.py
import pytest
from pyscf import gto, scf
from atomistic_foundation.mr.active_space import ActiveSpace
from atomistic_foundation.mr.stability import active_space_stability, StabilityReport


@pytest.mark.slow
def test_active_space_stability_reports_swing():
    # Small enough for a slow test: H2 / 6-31g has 4 orbitals -> CAS(2,2) base, +1 -> CAS(2,3).
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    base = ActiveSpace(n_elec=2, n_orb=2, ao_labels=("H 1s",), threshold=0.2, boundary_margin=0.5)
    rep = active_space_stability(mf, base, deltas=(1,), tol=2e-3)
    assert isinstance(rep, StabilityReport)
    assert 2 in rep.energies and 3 in rep.energies       # base and +1 both computed
    assert rep.max_swing >= 0.0
    assert isinstance(rep.stable, bool)
```

- [ ] **Step 2: Run → FAIL** (`uv run pytest tests/atomistic_foundation/test_stability.py -v` → ImportError).

- [ ] **Step 3: Implement `mr/stability.py`**

```python
"""Rigorous (expensive) barrier-vs-active-space stability check for an MR reference.

Runs CASSCF->NEVPT2 at the base active space and at perturbed sizes; if the total energy swings
beyond tol, the reference is active-space-sensitive and must be treated as marginal. This is the
honest, costly counterpart to active_space's cheap boundary_margin. Opt-in — never per-label.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class StabilityReport:
    energies: dict            # n_orb -> total energy (CASSCF e_tot + NEVPT2 correction)
    max_swing: float
    stable: bool


def _mr_energy(mf, n_orb, n_elec):
    from pyscf import mcscf, mrpt
    cas = mcscf.CASSCF(mf, n_orb, n_elec).run()
    if not cas.converged:
        raise RuntimeError(f"stability: CASSCF({n_orb},{n_elec}) did not converge")
    return float(cas.e_tot + mrpt.NEVPT(cas).kernel())


def active_space_stability(mf, base, deltas=(1,), tol: float = 2e-3) -> StabilityReport:
    n_mo = mf.mo_coeff.shape[1]
    energies = {base.n_orb: _mr_energy(mf, base.n_orb, base.n_elec)}
    for d in deltas:
        norb = base.n_orb + d
        if 0 < norb <= n_mo and norb not in energies:
            energies[norb] = _mr_energy(mf, norb, base.n_elec)
    vals = list(energies.values())
    swing = float(max(vals) - min(vals))
    return StabilityReport(energies=energies, max_swing=swing, stable=swing < tol)
```

- [ ] **Step 4: Run → PASS.** `uv run pytest tests/atomistic_foundation/test_stability.py -v` (slow; runs 2 NEVPT2 on H₂/6-31g — expect a few seconds to tens of seconds). Confirm it is `slow`-marked and thus excluded from `uv run pytest -m "not slow"`.

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/mr/stability.py tests/atomistic_foundation/test_stability.py
git commit -m "feat(af): opt-in barrier-vs-active-space stability check (CASSCF+NEVPT2, slow)"
```

---

### Task 3: wire `mr_label` — AVAS auto-select + record space & margin

**Files:**
- Modify: `atomistic_foundation/pipeline/labeler.py`
- Test: `tests/atomistic_foundation/test_labeler_cpu.py` (add cases)

**Interfaces:**
- Consumes: `select_active_space` (Task 1); existing `mr_label` body (CASSCF→NEVPT2 + convergence guards).
- Produces: `mr_label(species, active_space=None, functional_basis=..., backend=..., tags=(), ao_labels=None) -> Record` — if `active_space is None and ao_labels is not None`, build the reference `mf` and auto-select via `select_active_space(mf, ao_labels)`; if both None, still raise. Records the selected `(n_elec, n_orb)` in `active_space` and the `boundary_margin` as a `tags` provenance entry (`f"avas_margin={margin:.3f}"`).

- [ ] **Step 1: Write the failing tests** (add to `tests/atomistic_foundation/test_labeler_cpu.py`)

```python
def test_mr_label_auto_selects_active_space_via_avas():
    r = mr_label(_h2(), active_space=None, functional_basis="sto-3g",
                 backend=get_backend("cpu"), ao_labels=["H 1s"])
    assert r.active_space is not None and r.active_space[1] > 0        # (n_elec, n_orb) recorded
    assert any(t.startswith("avas_margin=") for t in r.tags)          # margin provenance recorded
    assert "nevpt2" in r.level.lower()

def test_mr_label_raises_without_any_active_space_source():
    with pytest.raises(ValueError):
        mr_label(_h2(), active_space=None, functional_basis="sto-3g",
                 backend=get_backend("cpu"), ao_labels=None)
```

(The existing `test_mr_label_requires_active_space` asserts the both-None raise via the old
signature — keep it; the new test makes the `ao_labels=None` path explicit.)

- [ ] **Step 2: Run → FAIL** (`test_mr_label_auto_selects...` → TypeError: unexpected `ao_labels`).

- [ ] **Step 3: Implement** — update `mr_label` in `labeler.py`. Add `ao_labels=None` param; after building `mol`+`mf` (reuse the existing HF build) and the HF-converged guard, if `active_space is None`:

```python
from ..mr.active_space import select_active_space
# ...in mr_label, signature: def mr_label(species, active_space, functional_basis, backend, tags=(), ao_labels=None):
    if active_space is None and ao_labels is None:
        raise ValueError("mr_label: MR requires active_space=(n_elec, n_orb) or ao_labels for AVAS")
    from pyscf import gto, scf, mcscf, mrpt
    mol = gto.M(atom=species.pyscf_atom(), basis=functional_basis,
                charge=species.charge, spin=species.spin, verbose=0)
    mf = (scf.UHF(mol) if species.mult > 1 else scf.RHF(mol)).run()
    if not mf.converged:
        raise RuntimeError("mr_label: HF reference did not converge")
    margin_tag = ()
    if active_space is None:
        sp = select_active_space(mf, ao_labels)
        n_elec, n_orb = sp.n_elec, sp.n_orb
        margin_tag = (f"avas_margin={sp.boundary_margin:.3f}",)
    else:
        n_elec, n_orb = active_space
    cas = mcscf.CASSCF(mf, n_orb, n_elec).run()
    if not cas.converged:
        raise RuntimeError("mr_label: CASSCF did not converge")
    e_nevpt2 = mrpt.NEVPT(cas).kernel()
    energy = float(cas.e_tot + e_nevpt2)
    return Record(atoms=species.atoms, element_desc=_element_desc(species),
                  electronic_feat=np.zeros((species.n_atom, 3)), energy=energy,
                  forces=np.zeros((species.n_atom, 3)), curvature=None,
                  level=f"NEVPT2({n_elec},{n_orb})/{functional_basis}", origin="mr_reference",
                  tags=tuple(tags) + margin_tag, active_space=(n_elec, n_orb))
```

  (Preserve the existing body's exact energy/level/Record construction; the diff is: new `ao_labels` param, the both-None raise message update, the AVAS branch, and the `margin_tag` in `tags`.)

- [ ] **Step 4: Run → PASS.** `uv run pytest tests/atomistic_foundation/test_labeler_cpu.py -v` — the two new tests pass, and the existing `test_mr_label_requires_active_space` / `test_mr_label_carries_active_space` stay green (H₂ CAS auto-selected converges). Then the full non-slow suite: `uv run pytest tests/atomistic_foundation/ -m "not slow" -q`.

- [ ] **Step 5: Commit**

```bash
git add atomistic_foundation/pipeline/labeler.py tests/atomistic_foundation/test_labeler_cpu.py
git commit -m "feat(af): mr_label auto-selects active space via AVAS, records margin provenance"
```

---

## Self-Review

**Spec coverage:** AVAS auto-selection + boundary_margin (§2 active_space) → Task 1; opt-in barrier-vs-space stability (§2 stability) → Task 2; `mr_label` AVAS wiring + provenance (§2 labeler) → Task 3; cost discipline (heavy MR `slow`) → Tasks 2/3; honest-reporting rules (margin always recorded, refuse without a source, guards preserved, margin-is-a-proxy doc) → all tasks + docstrings. ✓

**Grounding (measured on this pyscf):** `avas.AVAS` exposes `.ncas/.nelecas/.occ_weights/.vir_weights/.threshold`; N₂ "N 2p" gives a marginal 0.228-vs-0.2 selection (small boundary_margin); CASSCF(6,6)+NEVPT2 ≈ 42 s → all multi-NEVPT2 tests `slow`-marked, defaults at CAS(2,2)/H₂.

**Deferred (documented):** DMRG-NEVPT2/block2 (large active spaces); gate calibration against these references (needs the labeled set — next milestone); automatic `ao_labels` inference (kept a chemistry input); open-shell AVAS is exercised only if a radical test is added — Task 1's tests use closed-shell N₂/H₂; open-shell AVAS correctness is flagged as a plan-time verify and lands with real radical MR references, not M2's plumbing tests.

**Type consistency:** `select_active_space(mf, ao_labels, threshold) -> ActiveSpace(n_elec, n_orb, ao_labels, threshold, boundary_margin)` (Task 1) consumed by `active_space_stability(mf, base, deltas, tol)` (Task 2) and `mr_label(..., ao_labels)` (Task 3); `ActiveSpace.n_elec` intentionally `object` (int or (na,nb)) to carry AVAS's open-shell return unchanged. ✓

**Known M2 simplification (surface to reviewer):** `ActiveSpace.n_elec` is passed straight to `mcscf.CASSCF(mf, n_orb, n_elec)`; for closed-shell AVAS this is an int and works. Open-shell AVAS may return `(na, nb)` — CASSCF accepts that too, but M2's tests don't cover it (closed-shell only). Honest deferral, not a hidden bug.
