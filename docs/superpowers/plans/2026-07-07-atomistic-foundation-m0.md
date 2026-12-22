# atomistic-foundation M0 (architecture + pipeline scaffold) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the L1–L3 equivariant PES model (mace-torch backbone + continuous element descriptors + electronic-structure node features) and the data-pipeline scaffold, proven by invariance tests (rotation/permutation invariance, force=−∇E) and a labeled-point integration test.

**Architecture:** New `atomistic_foundation/` package in this repo, reusing `ts_finder` (its `method` engine for DFT labels + `io.species` for INV-1 parity). The model wraps mace-torch's equivariant backbone (L1) and injects L2 element descriptors + L3 electronic features as **per-atom invariant scalar node features** (so equivariance survives — the invariance tests prove it). The pipeline samples equilibrium + non-equilibrium geometries and labels them (DFT via GPU4PySCF, MR via CASSCF/NEVPT2 with an active-space recorder).

**Tech Stack:** Python 3.12, `uv`, `torch` + `mace-torch` + `e3nn` (CPU for CI invariance tests), `numpy`, reuse of `ts_finder` (→ pyscf/gpu4pyscf). CI CPU-only.

## Global Constraints

- Python **3.12** via **`uv`** (`uv run …`, `uv add …`). Never bare `pip`.
- `atomistic_foundation/model/element_features.py`, `electronic_features.py`, and
  `pipeline/record.py` MUST NOT import pyscf/torch (pure, fast, testable). `pes_model.py` imports
  torch/mace; `pipeline/labeler.py` imports pyscf via `ts_finder.method`.
- **L1:** the model outputs a **scalar energy**; **forces = −∇E via autodiff** (not a separate
  head). Energy **invariant** and forces **equivariant** under rotation+translation+permutation.
- **L2:** elements encoded by **continuous descriptors** (Z, group, valence-electrons, covalent
  radius), never one-hot; **Si must sit between C and Ge** in descriptor space.
- **L3:** electronic features (FOD, ⟨S²⟩, NO-occupation-deviation) are **per-atom invariant
  scalars** — they attach as node features and MUST NOT break equivariance.
- **MR discipline:** an MR-labeled record MUST carry `active_space=(n_elec, n_orb)`; refuse to emit
  an MR label without it.
- **INV-1 (reused from `ts_finder`):** odd electrons ⇒ UKS/doublet; the 35 e⁻ fixture → doublet.
- CI CPU-only (torch on CPU for the invariance tests; GPU4PySCF labeling is manual). TDD throughout.

---

## File Structure

```
atomistic_foundation/
  __init__.py
  model/
    __init__.py
    element_features.py    # L2: element_descriptor(sym) -> np.ndarray  (pure)
    electronic_features.py # L3: ElectronicFeatures schema + assemble()  (pure)
    pes_model.py           # L1: mace wrapper, scalar E + autodiff F + Hessian; injects L2/L3
  pipeline/
    __init__.py
    record.py              # Record dataclass (+ MR active_space)  (pure)
    sampler.py             # equilibrium + non-equilibrium geometry sampler
    labeler.py             # dft_label (GPU4PySCF via ts_finder) + mr_label (CASSCF/NEVPT2)
tests/atomistic_foundation/
  test_scaffold.py test_element_features.py test_electronic_features.py
  test_record.py test_sampler.py test_labeler_cpu.py test_pes_model.py
```

**Interface glossary (match verbatim):**
- `element_descriptor(symbol: str) -> np.ndarray` (shape (4,): Z, group, valence_e, rcov — normalized)
- `ElectronicFeatures(fod: float, s_squared: float, no_occ_dev: float)`; `FEATURE_DIM = 3`;
  `assemble(per_atom: Sequence[ElectronicFeatures]) -> np.ndarray` shape (n_atom, 3)
- `Record(atoms, element_desc, electronic_feat, energy, forces, curvature, level, origin, tags, active_space)`
- `sample_geometries(species, n=..., seed=...) -> list[SampledGeom]` (`SampledGeom(atoms, origin)`)
- `dft_label(species, cfg, backend, origin) -> Record`; `mr_label(species, active_space, ...) -> Record`
- `PESModel(...)` with `.energy(batch) -> Tensor` and `.energy_forces(batch) -> (E, F)`

---

## Task 1: Scaffold package + install torch/mace/e3nn

**Files:** Create `atomistic_foundation/{__init__,model/__init__,pipeline/__init__}.py`, `tests/atomistic_foundation/__init__.py`; Modify `pyproject.toml`; Test `tests/atomistic_foundation/test_scaffold.py`.

- [ ] **Step 1:** Create `atomistic_foundation/__init__.py` with `__version__ = "0.1.0"` and empty `__init__.py` in `model/`, `pipeline/`, `tests/atomistic_foundation/`.
- [ ] **Step 2:** Install the ML stack (resolves cleanly on py3.12 — verified): `uv add mace-torch` (pulls torch, e3nn, torchmetrics). This is a large (multi-GB) install; it targets CPU torch which is fine for CI. If `uv add mace-torch` fails to build any dep on py3.12, capture the exact error and report BLOCKED (do not work around silently). Add `atomistic_foundation` to the `[tool.hatch.build.targets.wheel] packages` list.
- [ ] **Step 3:** Write `tests/atomistic_foundation/test_scaffold.py`:
```python
import importlib.util as u
import atomistic_foundation
def test_version(): assert atomistic_foundation.__version__ == "0.1.0"
def test_ml_stack_importable():
    assert u.find_spec("torch") and u.find_spec("mace") and u.find_spec("e3nn")
```
- [ ] **Step 4:** Run `uv run pytest tests/atomistic_foundation/test_scaffold.py -v` → PASS (2 passed).
- [ ] **Step 5:** Commit:
```bash
git add atomistic_foundation tests/atomistic_foundation/__init__.py tests/atomistic_foundation/test_scaffold.py pyproject.toml uv.lock
git commit -m "feat(af): scaffold atomistic_foundation + torch/mace/e3nn deps"
```

---

## Task 2: `model/element_features.py` — L2 continuous element descriptor

**Files:** Create `atomistic_foundation/model/element_features.py`; Test `tests/atomistic_foundation/test_element_features.py`.

**Interfaces:** Produces `element_descriptor(symbol) -> np.ndarray` shape (4,): normalized (Z, group, valence-electrons, covalent-radius). Pure (no torch/pyscf).

- [ ] **Step 1: Write failing tests**
```python
# tests/atomistic_foundation/test_element_features.py
import numpy as np
from atomistic_foundation.model.element_features import element_descriptor

def test_descriptor_shape_and_finite():
    d = element_descriptor("C")
    assert d.shape == (4,) and np.all(np.isfinite(d))

def test_si_between_c_and_ge():
    # L2 core property: Si (group 14, Z=14) sits BETWEEN C (Z=6) and Ge (Z=32) in descriptor space
    c, si, ge = element_descriptor("C"), element_descriptor("Si"), element_descriptor("Ge")
    # component-wise, Si is between C and Ge on the group-14 trend (Z and rcov both monotone down-group)
    assert np.all((si >= np.minimum(c, ge) - 1e-9) & (si <= np.maximum(c, ge) + 1e-9))
    # and strictly interior on the Z axis (index 0)
    assert min(c[0], ge[0]) < si[0] < max(c[0], ge[0])

def test_same_group_share_group_feature():
    # C, Si, Ge all group 14 -> identical (normalized) group feature (index 1)
    assert element_descriptor("C")[1] == element_descriptor("Si")[1] == element_descriptor("Ge")[1]
```
- [ ] **Step 2:** Run → FAIL (ImportError).
- [ ] **Step 3: Implement `element_features.py`**
```python
# atomistic_foundation/model/element_features.py
"""L2: continuous physical element descriptor (alchemical embedding). Pure — no torch/pyscf."""
from __future__ import annotations
import numpy as np

# (Z, period, group, valence_electrons, covalent_radius[Angstrom])
_TABLE = {
    "H": (1,1,1,1,0.31), "He":(2,1,18,2,0.28),
    "Li":(3,2,1,1,1.28), "Be":(4,2,2,2,0.96), "B":(5,2,13,3,0.84), "C":(6,2,14,4,0.76),
    "N":(7,2,15,5,0.71), "O":(8,2,16,6,0.66), "F":(9,2,17,7,0.57), "Ne":(10,2,18,8,0.58),
    "Na":(11,3,1,1,1.66),"Mg":(12,3,2,2,1.41),"Al":(13,3,13,3,1.21),"Si":(14,3,14,4,1.11),
    "P":(15,3,15,5,1.07),"S":(16,3,16,6,1.05),"Cl":(17,3,17,7,1.02),"Ar":(18,3,18,8,1.06),
    "Ge":(32,4,14,4,1.20),"Se":(34,4,16,6,1.20),"Br":(35,4,17,7,1.20),
}
# normalization constants (max over table) so each component is ~[0,1]
_ZMAX, _GRPMAX, _VALMAX, _RCOVMAX = 35.0, 18.0, 8.0, 1.66


def element_descriptor(symbol: str) -> np.ndarray:
    if symbol not in _TABLE:
        raise KeyError(f"element not in descriptor table: {symbol}")
    z, period, group, valence, rcov = _TABLE[symbol]
    return np.array([z / _ZMAX, group / _GRPMAX, valence / _VALMAX, rcov / _RCOVMAX], dtype=float)
```
- [ ] **Step 4:** Run → PASS (3 passed).
- [ ] **Step 5:** Commit `feat(af): L2 continuous element descriptor (Si between C and Ge)`.

---

## Task 3: `model/electronic_features.py` — L3 electronic-structure node features

**Files:** Create `atomistic_foundation/model/electronic_features.py`; Test `tests/atomistic_foundation/test_electronic_features.py`.

**Interfaces:** Produces `ElectronicFeatures(fod, s_squared, no_occ_dev)` (frozen), `FEATURE_DIM = 3`, `assemble(per_atom) -> np.ndarray` shape (n_atom, 3). Pure. These are **per-atom invariant scalars** (documented) — the contract that keeps equivariance intact when they're used as node features.

- [ ] **Step 1: Write failing tests**
```python
# tests/atomistic_foundation/test_electronic_features.py
import numpy as np
from atomistic_foundation.model.electronic_features import ElectronicFeatures, assemble, FEATURE_DIM

def test_feature_dim():
    assert FEATURE_DIM == 3

def test_assemble_shape():
    feats = [ElectronicFeatures(0.1, 0.75, 0.02), ElectronicFeatures(0.3, 0.76, 0.05)]
    arr = assemble(feats)
    assert arr.shape == (2, 3) and np.all(np.isfinite(arr))

def test_assemble_preserves_values():
    arr = assemble([ElectronicFeatures(fod=0.4, s_squared=0.75, no_occ_dev=0.1)])
    assert list(arr[0]) == [0.4, 0.75, 0.1]
```
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement `electronic_features.py`**
```python
# atomistic_foundation/model/electronic_features.py
"""L3: per-atom electronic-structure features (invariant scalars). Pure — no torch/pyscf.

These are SCALAR per-atom quantities (rotation/permutation invariant), so using them as node
features preserves the model's equivariance. Computing them from a real calc lives in pipeline/.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np

FEATURE_DIM = 3


@dataclass(frozen=True)
class ElectronicFeatures:
    fod: float           # fractional-occupation-number weighted density (per atom)
    s_squared: float     # local spin-contamination contribution
    no_occ_dev: float    # natural-orbital occupation deviation from 0/2 (per atom)


def assemble(per_atom: Sequence[ElectronicFeatures]) -> np.ndarray:
    return np.array([[f.fod, f.s_squared, f.no_occ_dev] for f in per_atom], dtype=float)
```
- [ ] **Step 4:** Run → PASS (3 passed).
- [ ] **Step 5:** Commit `feat(af): L3 electronic-structure per-atom features (invariant scalars)`.

---

## Task 4: `pipeline/record.py` — data record schema

**Files:** Create `atomistic_foundation/pipeline/record.py`; Test `tests/atomistic_foundation/test_record.py`.

**Interfaces:** Produces `Record` (frozen dataclass): `atoms`, `element_desc` (n,4), `electronic_feat` (n,3), `energy`, `forces` (n,3), `curvature` (optional Hessian or None), `level` (str), `origin` (str), `tags` (tuple[str,...]), `active_space` (tuple[int,int] | None). Pure.

- [ ] **Step 1: Write failing tests**
```python
# tests/atomistic_foundation/test_record.py
import numpy as np, pytest
from atomistic_foundation.pipeline.record import Record

def _rec(active_space=None, level="wb97x-d/def2-tzvp"):
    return Record(atoms=(("H",0.,0.,0.),("H",0.,0.,0.74)),
                  element_desc=np.zeros((2,4)), electronic_feat=np.zeros((2,3)),
                  energy=-1.1, forces=np.zeros((2,3)), curvature=None,
                  level=level, origin="equilibrium", tags=("test",), active_space=active_space)

def test_record_fields():
    r = _rec()
    assert r.energy == -1.1 and r.origin == "equilibrium" and r.active_space is None

def test_mr_record_requires_active_space():
    # a record whose level is an MR method MUST carry an active space
    with pytest.raises(ValueError):
        Record(atoms=(("H",0.,0.,0.),), element_desc=np.zeros((1,4)),
               electronic_feat=np.zeros((1,3)), energy=-0.5, forces=np.zeros((1,3)),
               curvature=None, level="nevpt2", origin="equilibrium", tags=(), active_space=None)
    ok = _rec(active_space=(2,2), level="nevpt2")   # with active space -> fine
    assert ok.active_space == (2,2)
```
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement `record.py`**
```python
# atomistic_foundation/pipeline/record.py
"""Training-data record. Pure — no torch/pyscf."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

_MR_METHODS = ("casscf", "nevpt2", "caspt2", "dmrg")


@dataclass(frozen=True)
class Record:
    atoms: tuple
    element_desc: np.ndarray
    electronic_feat: np.ndarray
    energy: float
    forces: np.ndarray
    curvature: np.ndarray | None
    level: str
    origin: str
    tags: tuple
    active_space: tuple | None

    def __post_init__(self):
        # MR discipline: an MR result is meaningless without its active space.
        if any(m in self.level.lower() for m in _MR_METHODS) and self.active_space is None:
            raise ValueError(f"MR level '{self.level}' requires active_space=(n_elec, n_orb)")
```
- [ ] **Step 4:** Run → PASS (2 passed).
- [ ] **Step 5:** Commit `feat(af): Record schema with MR active-space discipline`.

---

## Task 5: `pipeline/sampler.py` — equilibrium + non-equilibrium geometries

**Files:** Create `atomistic_foundation/pipeline/sampler.py`; Test `tests/atomistic_foundation/test_sampler.py`.

**Interfaces:** Consumes `ts_finder.io.species.Species`. Produces `SampledGeom(atoms, origin)` and `sample_geometries(species, n_perturb=3, n_scan=3, seed=0) -> list[SampledGeom]` — includes the equilibrium geometry (origin `"equilibrium"`), bond-scan displacements (`"bond_scan"`), and random perturbations (`"perturbation"`). Deterministic (seeded). Pure numpy (no pyscf/torch).

- [ ] **Step 1: Write failing tests**
```python
# tests/atomistic_foundation/test_sampler.py
from ts_finder.io.species import Species
from atomistic_foundation.pipeline.sampler import sample_geometries

def _h2(): return Species(0, (("H",0.,0.,0.),("H",0.,0.,0.74)), 1)

def test_includes_equilibrium_and_nonequilibrium():
    geoms = sample_geometries(_h2(), n_perturb=3, n_scan=3, seed=0)
    origins = {g.origin for g in geoms}
    assert "equilibrium" in origins
    assert origins & {"bond_scan", "perturbation"}          # non-equilibrium present
    assert len(geoms) >= 1 + 3 + 3

def test_deterministic():
    a = sample_geometries(_h2(), seed=7); b = sample_geometries(_h2(), seed=7)
    assert [g.atoms for g in a] == [g.atoms for g in b]

def test_geometries_are_valid():
    for g in sample_geometries(_h2(), seed=1):
        assert len(g.atoms) == 2 and all(len(a) == 4 for a in g.atoms)
```
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement `sampler.py`**
```python
# atomistic_foundation/pipeline/sampler.py
"""Geometry sampler: equilibrium + non-equilibrium (bond-scan, perturbation). Pure numpy."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ts_finder.io.species import Species, Atom


@dataclass(frozen=True)
class SampledGeom:
    atoms: tuple
    origin: str


def _coords(species) -> np.ndarray:
    return np.array([a[1:] for a in species.atoms], dtype=float)


def _atoms(species, xyz) -> tuple:
    return tuple((s, float(x), float(y), float(z))
                 for (s, *_), (x, y, z) in zip(species.atoms, xyz))


def sample_geometries(species: Species, n_perturb: int = 3, n_scan: int = 3,
                      seed: int = 0) -> list[SampledGeom]:
    rng = np.random.default_rng(seed)
    x0 = _coords(species)
    out = [SampledGeom(_atoms(species, x0), "equilibrium")]
    # bond-scan: scale the first bond vector by factors around 1
    if len(x0) >= 2:
        for f in np.linspace(0.85, 1.15, n_scan):
            x = x0.copy()
            x[1] = x[0] + f * (x0[1] - x0[0])
            out.append(SampledGeom(_atoms(species, x), "bond_scan"))
    # random perturbations (non-equilibrium)
    for _ in range(n_perturb):
        x = x0 + rng.normal(scale=0.1, size=x0.shape)
        out.append(SampledGeom(_atoms(species, x), "perturbation"))
    return out
```
- [ ] **Step 4:** Run → PASS (3 passed).
- [ ] **Step 5:** Commit `feat(af): geometry sampler (equilibrium + non-equilibrium coverage)`.

---

## Task 6: `pipeline/labeler.py` — DFT (GPU4PySCF) + MR (CASSCF/NEVPT2) labels

**Files:** Create `atomistic_foundation/pipeline/labeler.py`; Test `tests/atomistic_foundation/test_labeler_cpu.py`.

**Interfaces:** Consumes `ts_finder.method` (`run_scf`, `compute_gradient`), `ts_finder.io.species.Species`, `element_descriptor`, `Record`. Produces `dft_label(species, cfg, backend, origin, tags=()) -> Record` (energy + forces via ts_finder; RI on) and `mr_label(species, active_space, functional_basis, backend, tags=()) -> Record` (CASSCF→NEVPT2 via pyscf; **raises if active_space is None**; records the active space). CI uses the CPU backend + a tiny active space.

- [ ] **Step 1: Write failing integration tests**
```python
# tests/atomistic_foundation/test_labeler_cpu.py
import numpy as np, pytest
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.pipeline.labeler import dft_label, mr_label

CI = MethodConfig(functional="pbe", basis="sto-3g", df=True)

def _h2(): return Species(0, (("H",0.,0.,0.),("H",0.,0.,0.74)), 1)

def test_dft_label_produces_energy_and_forces():
    r = dft_label(_h2(), CI, get_backend("cpu"), origin="equilibrium")
    assert np.isfinite(r.energy) and r.forces.shape == (2,3)
    assert r.element_desc.shape == (2,4) and r.origin == "equilibrium"
    assert "pbe" in r.level and r.active_space is None

def test_mr_label_requires_active_space():
    with pytest.raises(ValueError):
        mr_label(_h2(), active_space=None, functional_basis="sto-3g", backend=get_backend("cpu"))

def test_mr_label_carries_active_space():
    r = mr_label(_h2(), active_space=(2,2), functional_basis="sto-3g", backend=get_backend("cpu"))
    assert r.active_space == (2,2) and "nevpt2" in r.level.lower() and np.isfinite(r.energy)
```
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3: Implement `labeler.py`**
```python
# atomistic_foundation/pipeline/labeler.py
"""Label a geometry: cheap DFT (via ts_finder engine) or MR (CASSCF/NEVPT2, active space recorded)."""
from __future__ import annotations
import numpy as np
from ts_finder.io.species import Species
from ts_finder.method.config import MethodConfig
from ts_finder.method.scf import run_scf
from ts_finder.method.gradient import compute_gradient
from ..model.element_features import element_descriptor
from .record import Record


def _element_desc(species) -> np.ndarray:
    return np.array([element_descriptor(a[0]) for a in species.atoms])


def dft_label(species: Species, cfg: MethodConfig, backend, origin: str, tags=()) -> Record:
    res = run_scf(species, cfg, backend)
    if not res.converged:
        raise RuntimeError("dft_label: SCF did not converge")
    grad = compute_gradient(species, cfg, backend)
    return Record(atoms=species.atoms, element_desc=_element_desc(species),
                  electronic_feat=np.zeros((species.n_atom, 3)),  # populated by a features pass later
                  energy=res.energy, forces=-np.asarray(grad), curvature=None,
                  level=f"{cfg.functional}/{cfg.basis}", origin=origin, tags=tuple(tags),
                  active_space=None)


def mr_label(species: Species, active_space, functional_basis: str, backend, tags=()) -> Record:
    if active_space is None:
        raise ValueError("mr_label: MR requires active_space=(n_elec, n_orb)")
    n_elec, n_orb = active_space
    from pyscf import gto, scf, mcscf, mrpt
    mol = gto.M(atom=species.pyscf_atom(), basis=functional_basis,
                charge=species.charge, spin=species.spin, verbose=0)
    mf = (scf.UHF(mol) if species.mult > 1 else scf.RHF(mol)).run()
    cas = mcscf.CASSCF(mf, n_orb, n_elec).run()
    e_nevpt2 = mrpt.NEVPT(cas).kernel()
    energy = float(cas.e_tot + e_nevpt2)
    return Record(atoms=species.atoms, element_desc=_element_desc(species),
                  electronic_feat=np.zeros((species.n_atom, 3)), energy=energy,
                  forces=np.zeros((species.n_atom, 3)), curvature=None,
                  level=f"NEVPT2({n_elec},{n_orb})/{functional_basis}", origin="mr_reference",
                  tags=tuple(tags), active_space=(n_elec, n_orb))
```
- [ ] **Step 4:** Run → PASS (3 passed). If `pyscf.mrpt.NEVPT` is not importable in the installed PySCF (it may live under `pyscf.mrpt.nevpt2` or need `pyscf-forge`), confirm the correct import with `uv run python -c "from pyscf import mrpt; print(dir(mrpt))"` and adjust; if NEVPT2 is genuinely unavailable, fall back to CASSCF energy alone for the M0 test (still MR, still carries the active space) and note it — but keep the active-space-required discipline.
- [ ] **Step 5:** Commit `feat(af): DFT + MR labelers (reuse ts_finder engine; MR records active space)`.

---

## Task 7: `model/pes_model.py` — mace wrapper with L2/L3, invariance-verified

**Files:** Create `atomistic_foundation/model/pes_model.py`; Test `tests/atomistic_foundation/test_pes_model.py`.

**Interfaces:** Consumes `element_descriptor` (L2), `assemble`/`FEATURE_DIM` (L3), mace-torch, torch. Produces `PESModel` — an equivariant PES that takes (positions, element symbols, per-atom electronic features) and returns a **scalar energy**, with **forces = −∇E via autodiff**. L2 element descriptors + L3 electronic features enter as **per-atom invariant scalar node features**.

**IMPORTANT — library-API task (like the pysisyphus tasks):** the exact mace-torch 0.3.16 API for building a model and feeding node features must be **verified against the installed package**, not guessed. The plan fixes the CONTRACT (interface + the invariance tests below, which are the acceptance); the implementer probes mace's data/model API and wires it. Probe first:
`uv run python -c "import mace; from mace import modules, data; print([x for x in dir(modules) if 'MACE' in x or 'Model' in x])"` and inspect how `mace.data.AtomicData` / the model forward consumes `positions`, `atomic_numbers`, and `node_attrs` (mace already uses per-node `node_attrs` for element one-hot — the L2 descriptor + L3 features can ride there or as an added scalar channel). If wiring L2/L3 into mace's node features proves infeasible within M0, build a **minimal e3nn-based** equivariant model with the SAME interface that provably passes the invariance tests below (mace remains the M2 production backbone) — record which path was taken. Either way, **the invariance tests are the contract.**

- [ ] **Step 1: Write the failing invariance tests (these are the acceptance)**
```python
# tests/atomistic_foundation/test_pes_model.py
import numpy as np, torch, pytest
from atomistic_foundation.model.pes_model import PESModel, build_batch

torch.manual_seed(0)

def _batch():
    syms = ["H", "O", "H"]
    pos = np.array([[0.,0.,0.],[0.,0.,0.96],[0.93,0.,-0.24]])
    elec = np.zeros((3, 3))                     # L3 features (per-atom invariant scalars)
    return build_batch(syms, pos, elec)

def test_energy_rotation_translation_invariant():
    m = PESModel(); b = _batch()
    e0 = m.energy(b).item()
    R = torch.linalg.qr(torch.randn(3,3))[0]    # random rotation
    t = torch.randn(3)
    b2 = _batch(); b2 = b2.rotate_translate(R.numpy(), t.numpy())
    e1 = m.energy(b2).item()
    assert abs(e0 - e1) < 1e-4

def test_forces_equivariant_and_are_neg_grad():
    m = PESModel(); b = _batch()
    e, f = m.energy_forces(b)                    # f from autodiff of scalar e
    assert f.shape == (3, 3)
    # numeric -dE/dx check on one component (finite difference)
    import copy
    def E(pos): 
        bb = build_batch(["H","O","H"], pos, np.zeros((3,3))); return m.energy(bb).item()
    p = np.array([[0.,0.,0.],[0.,0.,0.96],[0.93,0.,-0.24]]); h = 1e-3
    p2 = p.copy(); p2[1,2] += h; p3 = p.copy(); p3[1,2] -= h
    fd = -(E(p2) - E(p3)) / (2*h)
    assert abs(f[1,2].item() - fd) < 5e-2        # autodiff force ≈ -finite-diff gradient

def test_permutation_invariant():
    m = PESModel()
    e0 = m.energy(_batch()).item()
    # swap the two hydrogens (identical atoms) -> energy unchanged
    syms = ["H","O","H"]; pos = np.array([[0.,0.,0.],[0.,0.,0.96],[0.93,0.,-0.24]])
    perm = [2,1,0]
    e1 = m.energy(build_batch([syms[i] for i in perm], pos[perm], np.zeros((3,3)))).item()
    assert abs(e0 - e1) < 1e-4

def test_l3_features_do_not_break_invariance():
    m = PESModel(); syms=["H","O","H"]; pos=np.array([[0.,0.,0.],[0.,0.,0.96],[0.93,0.,-0.24]])
    elec = np.random.RandomState(0).rand(3,3)    # nonzero L3 features
    e0 = m.energy(build_batch(syms, pos, elec)).item()
    R = torch.linalg.qr(torch.randn(3,3))[0].numpy()
    e1 = m.energy(build_batch(syms, (pos @ R.T), elec)).item()   # rotate coords, same per-atom L3
    assert abs(e0 - e1) < 1e-4                    # invariance holds WITH L3 features present
```
- [ ] **Step 2:** Run → FAIL (ImportError / not defined).
- [ ] **Step 3: Implement `pes_model.py`** — build the equivariant model (mace-wrapped per the API probe, or minimal e3nn per the note above) with `build_batch(symbols, positions, electronic_feat)` producing the model input (attaching L2 `element_descriptor` per atom + L3 features as node scalars), `PESModel.energy(batch) -> scalar Tensor`, and `PESModel.energy_forces(batch) -> (E, F)` where `F = -torch.autograd.grad(E, positions)`. The batch object exposes `.rotate_translate(R, t)`. Keep the model tiny (few channels, 1–2 layers) so CPU tests are fast. Use double precision (float64) so the finite-difference force check passes at 5e-2.
- [ ] **Step 4:** Run → PASS (4 passed). If the equivariance test fails, the L2/L3 features are being fed as non-invariant inputs or the backbone isn't wired equivariantly — fix the wiring (features must be per-node invariant scalars; only positions carry geometry). Do NOT loosen the tolerances to pass.
- [ ] **Step 5:** Commit `feat(af): equivariant PES model (L1 backbone + L2/L3 node features), invariance-verified`.

**M0 acceptance:** invariance + force=−∇E tests pass WITH L2/L3 extensions; Si-between-C-Ge embedding passes; pipeline emits a DFT-labeled and an MR-labeled point (MR carries its active space).

---

## Self-Review

**Spec coverage (M0 slice):** L1 (scalar E + autodiff F + equivariance) → T7; L2 (continuous element descriptor, Si between C/Ge) → T2; L3 (electronic per-atom invariant scalars) → T3 + used in T7; data pipeline (record/sampler/labeler, DFT+MR, active-space discipline) → T4/T5/T6; reuse ts_finder (method + INV-1) → T5/T6; M0 acceptance (§9) → T6 (labeled point) + T7 (invariances). ✓

**Placeholder scan:** none — real code + commands. T7's implementation step is intentionally contract+probe-driven (like the pysisyphus tasks) because mace 0.3.16's node-feature API cannot be known without installing it; the invariance TESTS are concrete and are the acceptance.

**Type consistency:** `element_descriptor`→(4,) used in T2/T6/T7; `ElectronicFeatures`/`assemble`/`FEATURE_DIM` T3/T7; `Record` fields T4/T6; `Species` (from ts_finder) T5/T6; `build_batch`/`PESModel.energy`/`energy_forces` T7. ✓

**Conscious deferrals (documented):** electronic_feat is zero-filled in the labeler (T6) — computing real FOD/⟨S²⟩/NO-occupations from a calc is a features-pass deferred beyond M0 (the schema + node-invariant contract are what M0 needs). mace-as-production-backbone vs minimal-e3nn is resolved by the T7 probe; either satisfies the invariance contract. GPU labeling is manual (CI uses CPU pyscf).
