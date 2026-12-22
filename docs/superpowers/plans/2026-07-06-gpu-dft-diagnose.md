# gpu-dft-diagnose Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a measure-first harness that runs GPU4PySCF single-point DFT over size-controlled system ladders, breaks each run into per-stage timings, fits scaling exponents, computes Amdahl ceilings, and emits an A/B/C diagnosis with a concrete recommendation.

**Architecture:** An engine-agnostic core (`systems/`, `analyze/`, `report/`) with **no PySCF import**, so the classifier, plots, and geometry are fully CPU-testable without a GPU. All PySCF / GPU4PySCF calls live behind `runner/`. Data flows `systems → mol → runner(RunRecord) → results.csv → analyze → Diagnosis → results.md`.

**Tech Stack:** Python 3.12, `uv`, `pyscf` (CPU tests/baseline), `gpu4pyscf-cuda12x` (real GPU runs), `numpy`, `scipy`, `pyyaml`; optional `matplotlib` (plots), `rdkit` (geometry embedding). Tests: `pytest`, CPU-only.

## Global Constraints

- Python **3.12**; managed with **`uv`** (`uv run …`, `uv add …`). Never call bare `pip`.
- `systems/`, `analyze/`, `report/` MUST NOT import `pyscf` or `gpu4pyscf` (keeps them GPU-free and testable). Only `runner/` may.
- All tests run **CPU-only, no GPU**. The GPU4PySCF path is exercised manually; any GPU test must `pytest.importorskip("gpu4pyscf")`.
- **Never fabricate stage splits.** Unattributable wall-time goes into `other = max(0, total − Σ known)`; the report labels it.
- Fit scaling primarily against **`N_bf`** (basis-function count), secondarily `N_atom`.
- Stage names are exactly: `jk`, `diag`, `xc`, `df`, `other`.
- Amdahl ceiling is `1/(1 − p)`; worked check `p=0.15 → 1.18`.
- Disease-B exponent threshold default `a ≳ 2.7` (config-exposed).
- Record `nvidia-smi` + all versions per run.
- TDD throughout: failing test → run-fail → minimal impl → run-pass → commit. Frequent commits.

---

## File Structure

```
pyproject.toml                     # uv project, deps, pytest config
gpu_dft_diagnose/
  __init__.py
  systems/
    __init__.py
    geometry.py    # Atom type, count_elements, min_pairwise_distance, formula_from_atoms
    system.py      # System dataclass (label, size, atoms) + pyscf_atom/to_xyz_block
    ladders.py     # alkane, water_cluster, acene generators + LADDERS registry
  runner/
    __init__.py
    records.py     # StageTimings, RunRecord (pure dataclasses, no pyscf)
    timing.py      # parse_stage_timings(log_text, total_wall) -> StageTimings (pure)
    backends.py    # Backend ABC, ScfRun, CPUBackend, GPUBackend, get_backend
    config.py      # RunConfig, load_config, expand_matrix
    driver.py      # run_single_point(...) -> RunRecord
  analyze/
    __init__.py
    scaling.py     # ScalingFit, fit_scaling
    amdahl.py      # amdahl_ceiling, joint_ceiling
    classifier.py  # stage_fractions, Diagnosis, Thresholds, classify, kernel_worthiness, estimate_throughput
  report/
    __init__.py
    csv.py         # write_csv, read_rows
    markdown.py    # build_report, write_markdown
    plots.py       # plot_scaling, plot_stack (matplotlib-guarded)
  cli.py           # argparse: run / analyze / report
configs/
  default.yaml     # default run matrix
tests/
  test_geometry.py test_system.py test_ladders.py
  test_timing.py test_records.py test_config.py
  test_scaling.py test_amdahl.py test_classifier.py
  test_csv.py test_markdown.py
  test_integration_cpu.py
  data/reference_energies.json
out/                                # gitignored: results.csv, results.md, plots/, logs
```

**Interface glossary** (names every task must match verbatim):

- `Atom = tuple[str, float, float, float]`
- `System(label: str, size: int, atoms: tuple[Atom, ...])` → `.formula`, `.n_atom`, `.pyscf_atom()`, `.to_xyz_block()`
- `StageTimings(jk, diag, xc, df, other: float)` → `.total`, `.as_dict()`
- `RunRecord(...)` → `.to_row() -> dict[str, str]`, classattr `FIELDS: list[str]`
- `ScfRun(energy, scf_iters, n_bf, log_text, peak_mem_mb)`
- `Backend.build_mol(system, basis)`, `.run_scf(mol, functional, df_on, verbose=5) -> ScfRun`, `.name`
- `ScalingFit(exponent, intercept, r2: float)`; `fit_scaling(sizes, times) -> ScalingFit`
- `amdahl_ceiling(p) -> float`; `joint_ceiling(ps) -> float`
- `stage_fractions(row) -> dict[str, float]`; `classify(exponent, fractions, thresholds) -> Diagnosis`
- `Diagnosis(disease, dominant_stage, dominant_fraction, ceiling, recommendation, kernel_verdict)`

---

## Milestone M1 — systems + tests

### Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`, `gpu_dft_diagnose/__init__.py`, `gpu_dft_diagnose/systems/__init__.py`, `gpu_dft_diagnose/runner/__init__.py`, `gpu_dft_diagnose/analyze/__init__.py`, `gpu_dft_diagnose/report/__init__.py`, `tests/__init__.py`
- Test: `tests/test_scaffold.py`

**Interfaces:**
- Consumes: nothing.
- Produces: importable package `gpu_dft_diagnose`; `uv run pytest` working.

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "gpu-dft-diagnose"
version = "0.1.0"
description = "Measure-first profiling & scaling harness for GPU4PySCF DFT"
requires-python = ">=3.12"
dependencies = [
    "numpy>=1.26",
    "scipy>=1.11",
    "pyyaml>=6.0",
    "pyscf>=2.5",
]

[project.optional-dependencies]
gpu = ["gpu4pyscf-cuda12x"]
plots = ["matplotlib>=3.8"]
embed = ["rdkit>=2024.3"]
dev = ["pytest>=8.0"]

[project.scripts]
gpu-dft-diagnose = "gpu_dft_diagnose.cli:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra"
```

- [ ] **Step 2: Create empty package `__init__.py` files**

Create `gpu_dft_diagnose/__init__.py` with `__version__ = "0.1.0"`. Create empty `__init__.py` in `systems/`, `runner/`, `analyze/`, `report/`, and `tests/`.

- [ ] **Step 3: Write scaffold test**

```python
# tests/test_scaffold.py
import gpu_dft_diagnose

def test_package_imports():
    assert gpu_dft_diagnose.__version__ == "0.1.0"
```

- [ ] **Step 4: Sync env and run test**

Run: `uv sync --extra dev && uv run pytest tests/test_scaffold.py -v`
Expected: PASS (1 passed). This also creates `.venv` and `uv.lock`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock gpu_dft_diagnose tests/__init__.py tests/test_scaffold.py
git commit -m "feat: project scaffold with uv + pytest"
```

---

### Task 2: Geometry helpers

**Files:**
- Create: `gpu_dft_diagnose/systems/geometry.py`
- Test: `tests/test_geometry.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `Atom = tuple[str, float, float, float]`; `count_elements(atoms) -> dict[str,int]`; `min_pairwise_distance(atoms) -> float`; `formula_from_atoms(atoms) -> str` (Hill notation: C, then H, then other elements alphabetical; counts of 1 omit the digit).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_geometry.py
import math
from gpu_dft_diagnose.systems.geometry import (
    count_elements, min_pairwise_distance, formula_from_atoms,
)

def test_count_elements():
    atoms = [("C", 0, 0, 0), ("H", 1, 0, 0), ("H", 0, 1, 0), ("C", 2, 0, 0)]
    assert count_elements(atoms) == {"C": 2, "H": 2}

def test_formula_hill_notation():
    atoms = [("C", 0, 0, 0)] * 6 + [("H", 0, 0, 0)] * 14
    assert formula_from_atoms(atoms) == "C6H14"

def test_formula_single_atom_no_digit():
    atoms = [("O", 0, 0, 0), ("H", 0, 0, 0), ("H", 0, 0, 0)]
    assert formula_from_atoms(atoms) == "H2O"

def test_min_pairwise_distance():
    atoms = [("H", 0, 0, 0), ("H", 0, 0, 0.74), ("H", 5, 5, 5)]
    assert math.isclose(min_pairwise_distance(atoms), 0.74, abs_tol=1e-9)
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_geometry.py -v`
Expected: FAIL (ImportError / module not found).

- [ ] **Step 3: Implement `geometry.py`**

```python
# gpu_dft_diagnose/systems/geometry.py
"""Pure geometry helpers. No PySCF import (engine-agnostic core)."""
from __future__ import annotations
import math
from collections import Counter
from typing import Sequence

Atom = tuple[str, float, float, float]


def count_elements(atoms: Sequence[Atom]) -> dict[str, int]:
    return dict(Counter(a[0] for a in atoms))


def formula_from_atoms(atoms: Sequence[Atom]) -> str:
    counts = count_elements(atoms)
    order: list[str] = []
    if "C" in counts:
        order.append("C")
    if "H" in counts:
        order.append("H")
    order += sorted(e for e in counts if e not in ("C", "H"))
    parts = []
    for el in order:
        n = counts[el]
        parts.append(el if n == 1 else f"{el}{n}")
    return "".join(parts)


def min_pairwise_distance(atoms: Sequence[Atom]) -> float:
    best = math.inf
    for i in range(len(atoms)):
        _, xi, yi, zi = atoms[i]
        for j in range(i + 1, len(atoms)):
            _, xj, yj, zj = atoms[j]
            d = math.dist((xi, yi, zi), (xj, yj, zj))
            if d < best:
                best = d
    return best
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_geometry.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/systems/geometry.py tests/test_geometry.py
git commit -m "feat: geometry helpers (elements, formula, min distance)"
```

---

### Task 3: System dataclass

**Files:**
- Create: `gpu_dft_diagnose/systems/system.py`
- Test: `tests/test_system.py`

**Interfaces:**
- Consumes: `geometry.Atom`, `geometry.formula_from_atoms`.
- Produces: `System(label: str, size: int, atoms: tuple[Atom, ...])` frozen dataclass with `.formula`, `.n_atom`, `.pyscf_atom() -> str` (semicolon-joined `"Sym x y z"`), `.to_xyz_block() -> str` (standard `.xyz`: count line, comment line, `Sym x y z` rows).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_system.py
from gpu_dft_diagnose.systems.system import System

def make():
    return System(label="water_m1", size=1,
                  atoms=(("O", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.96), ("H", 0.93, 0.0, -0.24)))

def test_formula_and_natom():
    s = make()
    assert s.formula == "H2O"
    assert s.n_atom == 3

def test_pyscf_atom_string():
    s = make()
    assert s.pyscf_atom() == "O 0.0 0.0 0.0; H 0.0 0.0 0.96; H 0.93 0.0 -0.24"

def test_xyz_block_header():
    s = make()
    lines = s.to_xyz_block().splitlines()
    assert lines[0] == "3"
    assert lines[1] == "water_m1 H2O"
    assert lines[2].startswith("O ")

def test_system_is_frozen():
    import dataclasses, pytest
    s = make()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.size = 2
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_system.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `system.py`**

```python
# gpu_dft_diagnose/systems/system.py
from __future__ import annotations
from dataclasses import dataclass
from .geometry import Atom, formula_from_atoms


@dataclass(frozen=True)
class System:
    label: str
    size: int
    atoms: tuple[Atom, ...]

    @property
    def formula(self) -> str:
        return formula_from_atoms(self.atoms)

    @property
    def n_atom(self) -> int:
        return len(self.atoms)

    def pyscf_atom(self) -> str:
        return "; ".join(f"{s} {x} {y} {z}" for s, x, y, z in self.atoms)

    def to_xyz_block(self) -> str:
        header = f"{self.n_atom}\n{self.label} {self.formula}"
        body = "\n".join(f"{s} {x} {y} {z}" for s, x, y, z in self.atoms)
        return f"{header}\n{body}"
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_system.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/systems/system.py tests/test_system.py
git commit -m "feat: System dataclass with pyscf/xyz serialization"
```

---

### Task 4: Alkane ladder generator

**Files:**
- Create: `gpu_dft_diagnose/systems/ladders.py`
- Test: `tests/test_ladders.py` (alkane section)

**Interfaces:**
- Consumes: `System`, `geometry.count_elements`, `geometry.min_pairwise_distance`.
- Produces: `alkane(n: int) -> System` — builds `C_{2n}H_{4n+2}` all-anti zig-zag with idealized geometry (C–C 1.54 Å, C–H 1.09 Å, tetrahedral). Label `f"alkane_n{n}"`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_ladders.py
import math, pytest
from gpu_dft_diagnose.systems.ladders import alkane
from gpu_dft_diagnose.systems.geometry import count_elements, min_pairwise_distance

@pytest.mark.parametrize("n", [1, 2, 5, 10])
def test_alkane_formula(n):
    s = alkane(n)
    assert count_elements(s.atoms) == {"C": 2 * n, "H": 4 * n + 2}
    assert s.formula == f"C{2*n}H{4*n+2}"

def test_alkane_no_atom_overlap():
    s = alkane(10)
    assert min_pairwise_distance(s.atoms) > 0.9   # no two atoms closer than a bond

def test_alkane_cc_bond_length():
    s = alkane(3)
    carbons = [a for a in s.atoms if a[0] == "C"]
    d = math.dist(carbons[0][1:], carbons[1][1:])
    assert math.isclose(d, 1.54, abs_tol=0.02)

def test_alkane_label_and_size():
    s = alkane(4)
    assert s.label == "alkane_n4" and s.size == 4
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_ladders.py -k alkane -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement alkane in `ladders.py`**

```python
# gpu_dft_diagnose/systems/ladders.py
"""Size-controlled system ladders. Engine-agnostic (no PySCF)."""
from __future__ import annotations
import math
from .geometry import Atom
from .system import System

_CC = 1.54          # C-C bond, Angstrom
_CH = 1.09          # C-H bond
_TET = math.radians(109.47)   # tetrahedral angle


def alkane(n: int) -> System:
    """C_{2n}H_{4n+2} all-anti zig-zag along x, idealized tetrahedral geometry."""
    if n < 1:
        raise ValueError("alkane n must be >= 1")
    n_c = 2 * n
    atoms: list[Atom] = []
    # Zig-zag backbone in the xy-plane. Projected C-C step along x and alternating y.
    half = _TET / 2.0
    dx = _CC * math.sin(half)
    dy = _CC * math.cos(half)
    carbons: list[tuple[float, float, float]] = []
    for i in range(n_c):
        x = i * dx
        y = dy if i % 2 else 0.0
        carbons.append((x, y, 0.0))
        atoms.append(("C", x, y, 0.0))
    # Backbone-normal directions for attaching H's (out of plane, +/- z and in-plane end caps).
    for i, (x, y, z) in enumerate(carbons):
        is_end = i in (0, n_c - 1)
        n_h = 3 if is_end else 2
        # place H's perpendicular to backbone: two out-of-plane (+/- z) always,
        # plus one in-plane pointing away from the chain for terminal carbons.
        hz = _CH * math.sin(_TET / 2.0)
        hy = (_CH * math.cos(_TET / 2.0)) * (1 if i % 2 == 0 else -1)
        atoms.append(("H", x, y + hy, z + hz))
        atoms.append(("H", x, y + hy, z - hz))
        if n_h == 3:
            sign = -1.0 if i == 0 else 1.0
            atoms.append(("H", x + sign * _CH, y - hy, z))
    return System(label=f"alkane_n{n}", size=n, atoms=tuple(atoms))
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_ladders.py -k alkane -v`
Expected: PASS (7 passed: 4 parametrized formula + 3 others).
If `test_alkane_no_atom_overlap` fails, widen the perpendicular H offset so `min_pairwise_distance > 0.9`; the C–H (1.09) and H–H spacings must all exceed 0.9 Å.

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/systems/ladders.py tests/test_ladders.py
git commit -m "feat: alkane ladder generator C_{2n}H_{4n+2}"
```

---

### Task 5: Water cluster generator

**Files:**
- Modify: `gpu_dft_diagnose/systems/ladders.py` (add `water_cluster`)
- Modify: `tests/test_ladders.py` (add water tests)

**Interfaces:**
- Consumes: `System`.
- Produces: `water_cluster(m: int) -> System` — `m` non-overlapping rigid water monomers (O–H 0.96 Å, H–O–H 104.5°) placed on a cubic grid with ≥3.0 Å spacing. Label `f"water_m{m}"`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_ladders.py  (append)
import math
from gpu_dft_diagnose.systems.ladders import water_cluster
from gpu_dft_diagnose.systems.geometry import count_elements, min_pairwise_distance

def test_water_formula():
    s = water_cluster(5)
    assert count_elements(s.atoms) == {"O": 5, "H": 10}

def test_water_oh_bond():
    s = water_cluster(1)
    o = next(a for a in s.atoms if a[0] == "O")
    h = next(a for a in s.atoms if a[0] == "H")
    assert math.isclose(math.dist(o[1:], h[1:]), 0.96, abs_tol=0.01)

def test_water_no_overlap():
    s = water_cluster(20)
    assert min_pairwise_distance(s.atoms) > 0.5   # within a monomer H-H ~1.5; across monomers >>
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_ladders.py -k water -v`
Expected: FAIL (ImportError of `water_cluster`).

- [ ] **Step 3: Implement `water_cluster`**

```python
# gpu_dft_diagnose/systems/ladders.py  (append)
_OH = 0.96
_HOH = math.radians(104.5)
_GRID = 3.2   # inter-monomer spacing, Angstrom


def _water_monomer(ox: float, oy: float, oz: float) -> list[Atom]:
    half = _HOH / 2.0
    h1 = ("H", ox + _OH * math.sin(half), oy + _OH * math.cos(half), oz)
    h2 = ("H", ox - _OH * math.sin(half), oy + _OH * math.cos(half), oz)
    return [("O", ox, oy, oz), h1, h2]


def water_cluster(m: int) -> System:
    """m rigid water monomers on a cubic grid, spacing _GRID (no overlap)."""
    if m < 1:
        raise ValueError("water m must be >= 1")
    side = math.ceil(m ** (1 / 3))
    atoms: list[Atom] = []
    placed = 0
    for ix in range(side):
        for iy in range(side):
            for iz in range(side):
                if placed >= m:
                    break
                atoms += _water_monomer(ix * _GRID, iy * _GRID, iz * _GRID)
                placed += 1
    return System(label=f"water_m{m}", size=m, atoms=tuple(atoms))
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_ladders.py -k water -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/systems/ladders.py tests/test_ladders.py
git commit -m "feat: water cluster ladder generator"
```

---

### Task 6: Acene generator + registry

**Files:**
- Modify: `gpu_dft_diagnose/systems/ladders.py` (add `acene`, `LADDERS`)
- Modify: `tests/test_ladders.py` (add acene tests)

**Interfaces:**
- Consumes: `System`.
- Produces: `acene(n_rings: int) -> System` — linear fused-benzene acene (n_rings=1 benzene C6H6, 2 naphthalene C10H8, …; general `C_{4r+2}H_{2r+4}`), planar, idealized C–C 1.40 Å / C–H 1.09 Å. Label `f"acene_r{r}"`. Plus `LADDERS: dict[str, callable]` = `{"alkane": alkane, "water": water_cluster, "acene": acene}`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_ladders.py  (append)
import pytest
from gpu_dft_diagnose.systems.ladders import acene, LADDERS

@pytest.mark.parametrize("r,c,h", [(1, 6, 6), (2, 10, 8), (3, 14, 10)])
def test_acene_formula(r, c, h):
    s = acene(r)
    from gpu_dft_diagnose.systems.geometry import count_elements
    assert count_elements(s.atoms) == {"C": c, "H": h}

def test_acene_planar():
    s = acene(3)
    assert all(abs(a[3]) < 1e-6 for a in s.atoms)   # all z ~ 0

def test_acene_no_overlap():
    from gpu_dft_diagnose.systems.geometry import min_pairwise_distance
    assert min_pairwise_distance(acene(4).atoms) > 0.9

def test_ladders_registry():
    assert set(LADDERS) == {"alkane", "water", "acene"}
    assert LADDERS["acene"] is acene
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_ladders.py -k "acene or registry" -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `acene` + `LADDERS`**

```python
# gpu_dft_diagnose/systems/ladders.py  (append)
_CC_AR = 1.40    # aromatic C-C
_CH_AR = 1.09


def acene(n_rings: int) -> System:
    """Linear acene C_{4r+2}H_{2r+4}, planar, idealized hexagonal lattice.

    Build the two zig-zag carbon rails (top/bottom) fused along x, then cap
    every carbon that has an open valence with an in-plane H.
    """
    if n_rings < 1:
        raise ValueError("acene n_rings must be >= 1")
    r = n_rings
    dx = _CC_AR * math.sqrt(3) / 2.0     # x-step between adjacent carbons in a rail
    dy = _CC_AR / 2.0                    # rail half-separation contribution
    y_top = _CC_AR                       # vertical gap between rails (approx)
    n_cols = 2 * r + 1                   # carbons per rail
    atoms: list[Atom] = []
    carbons: list[tuple[float, float, float]] = []
    for row, y0 in ((0, 0.0), (1, y_top)):
        for i in range(n_cols):
            x = i * dx
            # rails zig-zag in y to form hexagons
            y = y0 + (dy if (i % 2 == row) else 0.0)
            carbons.append((x, y, 0.0))
            atoms.append(("C", x, y, 0.0))
    # Attach H to perimeter carbons: the two rail ends and every "outer" carbon
    # whose neighbors leave a free valence. Heuristic: a carbon gets an H if it
    # has fewer than 3 carbon neighbors within 1.5*_CC_AR.
    def c_neighbors(idx):
        cx, cy, _ = carbons[idx]
        return sum(
            1 for j, (ox, oy, _) in enumerate(carbons)
            if j != idx and math.dist((cx, cy), (ox, oy)) < 1.5 * _CC_AR
        )
    for idx, (cx, cy, _) in enumerate(carbons):
        if c_neighbors(idx) < 3:
            # push H radially outward from centroid
            ux, uy = cx - (n_cols - 1) * dx / 2.0, cy - y_top / 2.0
            norm = math.hypot(ux, uy) or 1.0
            atoms.append(("H", cx + _CH_AR * ux / norm, cy + _CH_AR * uy / norm, 0.0))
    return System(label=f"acene_r{r}", size=r, atoms=tuple(atoms))


LADDERS = {"alkane": alkane, "water": water_cluster, "acene": acene}
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_ladders.py -v`
Expected: PASS (all ladder tests). If `test_acene_formula` H-count is off, tune the `c_neighbors < 3` threshold / radial placement until H counts equal `2r+4` and no overlap. **Do not** hardcode H positions per r; keep it generated.

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/systems/ladders.py tests/test_ladders.py
git commit -m "feat: acene ladder generator + LADDERS registry"
```

**M1 acceptance:** `uv run pytest tests/test_geometry.py tests/test_system.py tests/test_ladders.py -v` all green.

---

## Milestone M2 — runner (CPU first)

### Task 7: Records (StageTimings, RunRecord)

**Files:**
- Create: `gpu_dft_diagnose/runner/records.py`
- Test: `tests/test_records.py`

**Interfaces:**
- Consumes: nothing (pure, no pyscf).
- Produces:
  - `StageTimings(jk, diag, xc, df, other: float)` with `.total` (sum) and `.as_dict() -> dict[str,float]`.
  - `RunRecord` dataclass fields: `label, formula, size, n_atom, n_bf, functional, basis, df_on, total_wall, timings: StageTimings, scf_iters, energy, peak_mem_mb, engine, engine_version, pyscf_version, gpu_model, timestamp`. Classattr `FIELDS: list[str]` (flat column order). Method `.to_row() -> dict[str,str]` flattening `timings` into `jk,diag,xc,df,other` columns.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_records.py
from gpu_dft_diagnose.runner.records import StageTimings, RunRecord

def test_stage_total_and_dict():
    st = StageTimings(jk=1.0, diag=0.5, xc=0.25, df=0.1, other=0.15)
    assert st.total == 2.0
    assert st.as_dict()["xc"] == 0.25

def make_record():
    return RunRecord(
        label="alkane_n1", formula="C2H6", size=1, n_atom=8, n_bf=30,
        functional="pbe", basis="def2-svp", df_on=False, total_wall=2.0,
        timings=StageTimings(1.0, 0.5, 0.25, 0.1, 0.15), scf_iters=8,
        energy=-79.5, peak_mem_mb=100.0, engine="cpu", engine_version="pyscf-2.6",
        pyscf_version="2.6", gpu_model="none", timestamp="2026-07-06T00:00:00",
    )

def test_fields_and_to_row():
    rec = make_record()
    row = rec.to_row()
    for col in ("label", "n_bf", "jk", "diag", "xc", "df", "other", "energy"):
        assert col in row
    assert row["jk"] == "1.0"
    assert set(row.keys()) == set(RunRecord.FIELDS)
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_records.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `records.py`**

```python
# gpu_dft_diagnose/runner/records.py
from __future__ import annotations
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class StageTimings:
    jk: float
    diag: float
    xc: float
    df: float
    other: float

    @property
    def total(self) -> float:
        return self.jk + self.diag + self.xc + self.df + self.other

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class RunRecord:
    label: str
    formula: str
    size: int
    n_atom: int
    n_bf: int
    functional: str
    basis: str
    df_on: bool
    total_wall: float
    timings: StageTimings
    scf_iters: int
    energy: float
    peak_mem_mb: float
    engine: str
    engine_version: str
    pyscf_version: str
    gpu_model: str
    timestamp: str

    FIELDS = [
        "label", "formula", "size", "n_atom", "n_bf", "functional", "basis",
        "df_on", "total_wall", "jk", "diag", "xc", "df", "other", "scf_iters",
        "energy", "peak_mem_mb", "engine", "engine_version", "pyscf_version",
        "gpu_model", "timestamp",
    ]

    def to_row(self) -> dict[str, str]:
        base = {
            "label": self.label, "formula": self.formula, "size": self.size,
            "n_atom": self.n_atom, "n_bf": self.n_bf, "functional": self.functional,
            "basis": self.basis, "df_on": self.df_on, "total_wall": self.total_wall,
            "scf_iters": self.scf_iters, "energy": self.energy,
            "peak_mem_mb": self.peak_mem_mb, "engine": self.engine,
            "engine_version": self.engine_version, "pyscf_version": self.pyscf_version,
            "gpu_model": self.gpu_model, "timestamp": self.timestamp,
        }
        base.update(self.timings.as_dict())
        return {k: str(base[k]) for k in self.FIELDS}
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_records.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/runner/records.py tests/test_records.py
git commit -m "feat: StageTimings + RunRecord dataclasses"
```

---

### Task 8: Stage-timing log parser

**Files:**
- Create: `gpu_dft_diagnose/runner/timing.py`
- Test: `tests/test_timing.py`

**Interfaces:**
- Consumes: `records.StageTimings`.
- Produces: `parse_stage_timings(log_text: str, total_wall: float) -> StageTimings`. Parses PySCF/GPU4PySCF verbose timer lines of the form `CPU time for <label> <cpu> sec, wall time <wall> sec`, sums `wall` per stage by keyword, and sets `other = max(0.0, total_wall − Σ known)`. If Σ known > total_wall (nested-timer double count), clamp each known stage proportionally so Σ == total_wall and set other=0. Keyword→stage map documented inline.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_timing.py
import math
from gpu_dft_diagnose.runner.timing import parse_stage_timings

SAMPLE = """
init guess
    CPU time for vj and vk      1.20 sec, wall time  0.80 sec
    CPU time for vxc            0.40 sec, wall time  0.30 sec
    CPU time for eig            0.10 sec, wall time  0.05 sec
    CPU time for vj and vk      1.10 sec, wall time  0.70 sec
    CPU time for vxc            0.35 sec, wall time  0.25 sec
    CPU time for eig            0.10 sec, wall time  0.05 sec
scf converged
"""

def test_parse_sums_by_stage():
    st = parse_stage_timings(SAMPLE, total_wall=3.0)
    assert math.isclose(st.jk, 1.5, abs_tol=1e-9)     # 0.80 + 0.70
    assert math.isclose(st.xc, 0.55, abs_tol=1e-9)    # 0.30 + 0.25
    assert math.isclose(st.diag, 0.10, abs_tol=1e-9)  # 0.05 + 0.05
    assert math.isclose(st.other, 3.0 - 2.15, abs_tol=1e-9)

def test_df_stage_detected():
    log = "    CPU time for df cderi     0.50 sec, wall time  0.40 sec\n"
    st = parse_stage_timings(log, total_wall=1.0)
    assert math.isclose(st.df, 0.40, abs_tol=1e-9)
    assert math.isclose(st.other, 0.60, abs_tol=1e-9)

def test_other_never_negative_and_clamps():
    # known wall (2.0) exceeds total (1.0) -> proportional clamp, other == 0
    log = ("    CPU time for vj and vk  9 sec, wall time  1.0 sec\n"
           "    CPU time for vxc        9 sec, wall time  1.0 sec\n")
    st = parse_stage_timings(log, total_wall=1.0)
    assert st.other == 0.0
    assert math.isclose(st.total, 1.0, abs_tol=1e-9)
    assert math.isclose(st.jk, 0.5, abs_tol=1e-9)

def test_unknown_lines_go_to_other():
    log = "    CPU time for something_weird  1 sec, wall time  0.3 sec\n"
    st = parse_stage_timings(log, total_wall=1.0)
    assert st.jk == 0.0 and math.isclose(st.other, 1.0, abs_tol=1e-9)
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_timing.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `timing.py`**

```python
# gpu_dft_diagnose/runner/timing.py
"""Parse PySCF / GPU4PySCF verbose timer lines into StageTimings.

Honest & coarse: unattributable wall-time -> `other`. Never fabricate splits.
Timer line format (PySCF logger.timer): 'CPU time for <label> <c> sec, wall time <w> sec'.
"""
from __future__ import annotations
import re
from .records import StageTimings

_LINE = re.compile(
    r"CPU time for\s+(?P<label>.+?)\s+[\d.]+\s*sec,\s*wall time\s+(?P<wall>[\d.]+)\s*sec"
)

# keyword (substring, lowercased) -> stage. Order matters: first match wins.
_KEYWORDS: list[tuple[str, str]] = [
    ("vj and vk", "jk"), ("vk", "jk"), ("vj", "jk"), ("get_jk", "jk"),
    ("j and k", "jk"),
    ("vxc", "xc"), ("nr_rks", "xc"), ("nr_uks", "xc"), ("becke", "xc"),
    ("numint", "xc"),
    ("cderi", "df"), ("int3c", "df"), (" df ", "df"), ("density fit", "df"),
    ("eig", "diag"), ("diag", "diag"), ("scf_diis", "diag"), ("cholesky", "diag"),
]


def _stage_for(label: str) -> str | None:
    low = f" {label.lower()} "
    for kw, stage in _KEYWORDS:
        if kw in low:
            return stage
    return None


def parse_stage_timings(log_text: str, total_wall: float) -> StageTimings:
    sums = {"jk": 0.0, "diag": 0.0, "xc": 0.0, "df": 0.0}
    for m in _LINE.finditer(log_text):
        stage = _stage_for(m.group("label"))
        if stage is not None:
            sums[stage] += float(m.group("wall"))
    known = sum(sums.values())
    if known > total_wall and known > 0:
        scale = total_wall / known
        sums = {k: v * scale for k, v in sums.items()}
        other = 0.0
    else:
        other = max(0.0, total_wall - known)
    return StageTimings(jk=sums["jk"], diag=sums["diag"], xc=sums["xc"],
                        df=sums["df"], other=other)
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_timing.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/runner/timing.py tests/test_timing.py
git commit -m "feat: verbose-log stage-timing parser (honest 'other')"
```

---

### Task 9: Config loader

**Files:**
- Create: `gpu_dft_diagnose/runner/config.py`, `configs/default.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing (pure).
- Produces:
  - `RunConfig` dataclass: `ladders: dict[str, list[int]]` (name→sizes), `functionals: list[str]`, `bases: list[str]`, `df_options: list[bool]`, `engine: str`, `basis_spot_check: dict[str, list[int]] | None`, `thresholds: dict[str, float]`.
  - `load_config(path) -> RunConfig`.
  - `expand_matrix(cfg) -> list[dict]` — each dict `{ladder, size, functional, basis, df_on}`. Rule: `df_options` applies only to hybrid functionals (`b3lyp`, `wb97x*`); pure GGA (`pbe`) always `df_on=False`. `basis_spot_check` restricts which sizes use the TZVP-type bases.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_config.py
from gpu_dft_diagnose.runner.config import RunConfig, load_config, expand_matrix

def test_load_default(tmp_path):
    cfg = load_config("configs/default.yaml")
    assert "alkane" in cfg.ladders
    assert "pbe" in cfg.functionals
    assert cfg.thresholds["b_exponent"] >= 2.0

def test_expand_matrix_df_only_for_hybrid():
    cfg = RunConfig(
        ladders={"alkane": [1, 2]}, functionals=["pbe", "b3lyp"],
        bases=["def2-svp"], df_options=[False, True], engine="cpu",
        basis_spot_check=None, thresholds={"b_exponent": 2.7},
    )
    jobs = expand_matrix(cfg)
    pbe = [j for j in jobs if j["functional"] == "pbe"]
    b3 = [j for j in jobs if j["functional"] == "b3lyp"]
    assert all(j["df_on"] is False for j in pbe)       # GGA never DF-varied
    assert {j["df_on"] for j in b3} == {False, True}   # hybrid gets both

def test_expand_matrix_spot_check_limits_basis():
    cfg = RunConfig(
        ladders={"alkane": [1, 2, 3]}, functionals=["pbe"],
        bases=["def2-svp", "def2-tzvp"], df_options=[False], engine="cpu",
        basis_spot_check={"def2-tzvp": [1]}, thresholds={"b_exponent": 2.7},
    )
    jobs = expand_matrix(cfg)
    tzvp = [j for j in jobs if j["basis"] == "def2-tzvp"]
    assert {j["size"] for j in tzvp} == {1}            # only spot-check size
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL (ImportError / missing yaml).

- [ ] **Step 3: Implement `config.py` and `configs/default.yaml`**

```python
# gpu_dft_diagnose/runner/config.py
from __future__ import annotations
from dataclasses import dataclass
import yaml

_HYBRIDS = ("b3lyp", "wb97x", "wb97m", "pbe0")


def _is_hybrid(functional: str) -> bool:
    return any(functional.lower().startswith(h) for h in _HYBRIDS)


@dataclass
class RunConfig:
    ladders: dict[str, list[int]]
    functionals: list[str]
    bases: list[str]
    df_options: list[bool]
    engine: str
    basis_spot_check: dict[str, list[int]] | None
    thresholds: dict[str, float]


def load_config(path) -> RunConfig:
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    return RunConfig(
        ladders={k: list(v) for k, v in raw["ladders"].items()},
        functionals=list(raw["functionals"]),
        bases=list(raw["bases"]),
        df_options=list(raw.get("df_options", [False])),
        engine=raw.get("engine", "cpu"),
        basis_spot_check=raw.get("basis_spot_check"),
        thresholds=raw.get("thresholds", {"b_exponent": 2.7}),
    )


def expand_matrix(cfg: RunConfig) -> list[dict]:
    jobs: list[dict] = []
    for ladder, sizes in cfg.ladders.items():
        for size in sizes:
            for basis in cfg.bases:
                if cfg.basis_spot_check and basis in cfg.basis_spot_check:
                    if size not in cfg.basis_spot_check[basis]:
                        continue
                for functional in cfg.functionals:
                    df_opts = cfg.df_options if _is_hybrid(functional) else [False]
                    for df_on in sorted(set(df_opts)):
                        jobs.append({
                            "ladder": ladder, "size": size, "functional": functional,
                            "basis": basis, "df_on": bool(df_on),
                        })
    return jobs
```

```yaml
# configs/default.yaml
engine: cpu            # 'cpu' for baseline/tests, 'gpu' for real runs
ladders:
  alkane: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
  water:  [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
  acene:  [1, 2, 3, 4, 5]
functionals: [pbe, b3lyp]
bases: [def2-svp, def2-tzvp]
df_options: [false, true]      # applied to hybrids only
basis_spot_check:
  def2-tzvp: [1, 2, 3, 4, 5]   # TZVP only on the smaller half
thresholds:
  b_exponent: 2.7
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/runner/config.py configs/default.yaml tests/test_config.py
git commit -m "feat: YAML run-matrix config + expansion (DF hybrid-only, spot-check basis)"
```

---

### Task 10: CPU backend + driver + integration

**Files:**
- Create: `gpu_dft_diagnose/runner/backends.py`, `gpu_dft_diagnose/runner/driver.py`, `tests/data/reference_energies.json`
- Test: `tests/test_integration_cpu.py`

**Interfaces:**
- Consumes: `System`, `StageTimings`, `RunRecord`, `parse_stage_timings`, `LADDERS`.
- Produces:
  - `ScfRun(energy: float, scf_iters: int, n_bf: int, log_text: str, peak_mem_mb: float)`.
  - `Backend` ABC: `.name: str`, `.build_mol(system, basis)`, `.run_scf(mol, functional, df_on, verbose=5) -> ScfRun`, `.versions() -> dict`, `.gpu_model() -> str`.
  - `CPUBackend`, and `get_backend(name: str) -> Backend`.
  - `run_single_point(system, functional, basis, df_on, backend, timestamp) -> RunRecord`.

- [ ] **Step 1: Write failing integration test**

```python
# tests/test_integration_cpu.py
import json, math, pytest
from gpu_dft_diagnose.systems.ladders import alkane
from gpu_dft_diagnose.runner.backends import get_backend
from gpu_dft_diagnose.runner.driver import run_single_point

REF = json.load(open("tests/data/reference_energies.json"))

@pytest.mark.parametrize("n", [1, 2])
def test_cpu_energy_matches_reference(n):
    backend = get_backend("cpu")
    rec = run_single_point(alkane(n), "pbe", "sto-3g", False, backend, "t0")
    key = f"alkane_n{n}_pbe_sto-3g"
    assert math.isclose(rec.energy, REF[key], abs_tol=1e-4)

def test_record_fields_populated():
    backend = get_backend("cpu")
    rec = run_single_point(alkane(1), "pbe", "sto-3g", False, backend, "t0")
    assert rec.n_bf > 0 and rec.scf_iters > 0
    assert rec.timings.total > 0
    assert rec.engine == "cpu"
    assert math.isclose(rec.timings.total, rec.total_wall, abs_tol=1e-6)
```

- [ ] **Step 2: Generate the reference file, then run test to see it fail on missing impl**

First create `tests/data/reference_energies.json` by computing the reference once with a throwaway snippet (this is the stored ground truth):

Run:
```bash
uv run python -c "
import json
from pyscf import gto, dft
from gpu_dft_diagnose.systems.ladders import alkane
ref = {}
for n in (1, 2):
    s = alkane(n)
    mol = gto.M(atom=s.pyscf_atom(), basis='sto-3g', verbose=0)
    mf = dft.RKS(mol); mf.xc = 'pbe'
    ref[f'alkane_n{n}_pbe_sto-3g'] = float(mf.kernel())
json.dump(ref, open('tests/data/reference_energies.json', 'w'), indent=2)
print(ref)
"
```
Then Run: `uv run pytest tests/test_integration_cpu.py -v`
Expected: FAIL (ImportError of `backends`/`driver`).

- [ ] **Step 3: Implement `backends.py`**

```python
# gpu_dft_diagnose/runner/backends.py
from __future__ import annotations
import io, time, resource
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ScfRun:
    energy: float
    scf_iters: int
    n_bf: int
    log_text: str
    peak_mem_mb: float


class Backend(ABC):
    name: str

    @abstractmethod
    def build_mol(self, system, basis): ...

    @abstractmethod
    def run_scf(self, mol, functional: str, df_on: bool, verbose: int = 5) -> ScfRun: ...

    @abstractmethod
    def versions(self) -> dict: ...

    @abstractmethod
    def gpu_model(self) -> str: ...


class CPUBackend(Backend):
    name = "cpu"

    def build_mol(self, system, basis):
        from pyscf import gto
        return gto.M(atom=system.pyscf_atom(), basis=basis, verbose=0)

    def run_scf(self, mol, functional, df_on, verbose=5):
        from pyscf import dft, lib
        buf = io.StringIO()
        mf = dft.RKS(mol)
        mf.xc = functional
        if df_on:
            mf = mf.density_fit()
        mf.verbose = verbose
        mf.stdout = buf                      # capture logger.timer lines
        t0 = time.perf_counter()
        energy = mf.kernel()
        wall = time.perf_counter() - t0
        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return ScfRun(
            energy=float(energy),
            scf_iters=int(getattr(mf, "cycles", getattr(mf, "niter", 1)) or 1),
            n_bf=int(mol.nao_nr()),
            log_text=buf.getvalue(),
            peak_mem_mb=peak_kb / 1024.0,
        )
        # NOTE: `wall` is returned via the driver, which times the whole call too.

    def versions(self) -> dict:
        import pyscf
        return {"engine": "cpu", "engine_version": f"pyscf-{pyscf.__version__}",
                "pyscf_version": pyscf.__version__}

    def gpu_model(self) -> str:
        return "none"


def get_backend(name: str) -> Backend:
    if name == "cpu":
        return CPUBackend()
    if name == "gpu":
        from .backends_gpu import GPUBackend      # lazy: only import when asked
        return GPUBackend()
    raise ValueError(f"unknown backend: {name}")
```

Note: `mf.cycles`/`mf.niter` naming varies by PySCF version; the `getattr` fallback chain handles both and defaults to 1. If neither attribute exists in the installed version, count SCF iterations by parsing `log_text` for `cycle=` lines in the driver instead — but first confirm which attribute the installed PySCF exposes with `uv run python -c "from pyscf import dft; print([a for a in dir(dft.RKS) if 'cyc' in a or 'iter' in a])"`.

- [ ] **Step 4: Implement `driver.py`**

```python
# gpu_dft_diagnose/runner/driver.py
from __future__ import annotations
import time
from .records import RunRecord
from .timing import parse_stage_timings


def run_single_point(system, functional, basis, df_on, backend, timestamp) -> RunRecord:
    mol = backend.build_mol(system, basis)
    t0 = time.perf_counter()
    scf = backend.run_scf(mol, functional, df_on, verbose=5)
    total_wall = time.perf_counter() - t0
    timings = parse_stage_timings(scf.log_text, total_wall)
    vers = backend.versions()
    return RunRecord(
        label=system.label, formula=system.formula, size=system.size,
        n_atom=system.n_atom, n_bf=scf.n_bf, functional=functional, basis=basis,
        df_on=df_on, total_wall=total_wall, timings=timings, scf_iters=scf.scf_iters,
        energy=scf.energy, peak_mem_mb=scf.peak_mem_mb, engine=backend.name,
        engine_version=vers["engine_version"], pyscf_version=vers["pyscf_version"],
        gpu_model=backend.gpu_model(), timestamp=timestamp,
    )
```

- [ ] **Step 5: Run to verify pass**

Run: `uv run pytest tests/test_integration_cpu.py -v`
Expected: PASS (3 passed). `timings.total == total_wall` holds because `other` absorbs the remainder.

- [ ] **Step 6: Commit**

```bash
git add gpu_dft_diagnose/runner/backends.py gpu_dft_diagnose/runner/driver.py tests/test_integration_cpu.py tests/data/reference_energies.json
git commit -m "feat: CPU PySCF backend + single-point driver (energies match reference)"
```

**M2 acceptance:** small alkanes run on CPU; `StageTimings` populated; energies match reference.

---

## Milestone M3 — GPU path (manual, not CI)

### Task 11: GPU backend

**Files:**
- Create: `gpu_dft_diagnose/runner/backends_gpu.py`, `scripts/gpu_smoke.py`
- Test: `tests/test_gpu_backend.py` (import-guarded, skipped without GPU)

**Interfaces:**
- Consumes: `Backend`, `ScfRun`.
- Produces: `GPUBackend(Backend)` with `.name = "gpu"`, mirroring `CPUBackend` but using `gpu4pyscf.dft.RKS` and reporting real GPU memory + GPU model. `get_backend("gpu")` returns it (wired in Task 10).

- [ ] **Step 1: Implement `backends_gpu.py`**

```python
# gpu_dft_diagnose/runner/backends_gpu.py
from __future__ import annotations
import io, subprocess
from .backends import Backend, ScfRun


class GPUBackend(Backend):
    name = "gpu"

    def build_mol(self, system, basis):
        from pyscf import gto
        return gto.M(atom=system.pyscf_atom(), basis=basis, verbose=0)

    def run_scf(self, mol, functional, df_on, verbose=5):
        from gpu4pyscf import dft
        import cupy
        buf = io.StringIO()
        mf = dft.RKS(mol)
        mf.xc = functional
        if df_on:
            mf = mf.density_fit()
        mf.verbose = verbose
        mf.stdout = buf
        energy = mf.kernel()
        mempool = cupy.get_default_memory_pool()
        peak_mb = mempool.total_bytes() / (1024.0 ** 2)
        return ScfRun(
            energy=float(energy),
            scf_iters=int(getattr(mf, "cycles", getattr(mf, "niter", 1)) or 1),
            n_bf=int(mol.nao_nr()),
            log_text=buf.getvalue(),
            peak_mem_mb=peak_mb,
        )

    def versions(self) -> dict:
        import pyscf, gpu4pyscf
        return {"engine": "gpu",
                "engine_version": f"gpu4pyscf-{gpu4pyscf.__version__}",
                "pyscf_version": pyscf.__version__}

    def gpu_model(self) -> str:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True)
            return out.strip().splitlines()[0]
        except Exception:
            return "unknown-gpu"
```

- [ ] **Step 2: Write import-guarded test**

```python
# tests/test_gpu_backend.py
import pytest
gpu4pyscf = pytest.importorskip("gpu4pyscf")   # skip entire module without GPU stack

from gpu_dft_diagnose.systems.ladders import alkane
from gpu_dft_diagnose.runner.backends import get_backend
from gpu_dft_diagnose.runner.driver import run_single_point

def test_gpu_run_smoke():
    backend = get_backend("gpu")
    rec = run_single_point(alkane(1), "pbe", "def2-svp", False, backend, "t0")
    assert rec.engine == "gpu" and rec.n_bf > 0
    assert rec.gpu_model != "none"
```

- [ ] **Step 3: Run test (expected: skipped on CI, real on GPU box)**

Run: `uv run pytest tests/test_gpu_backend.py -v`
Expected on a box without gpu4pyscf: `1 skipped`. On the GPU box after `uv sync --extra gpu`: PASS.

- [ ] **Step 4: Add smoke script for manual GPU validation**

```python
# scripts/gpu_smoke.py
"""Manual GPU validation: run one alkane on the GPU and print the record."""
from gpu_dft_diagnose.systems.ladders import alkane
from gpu_dft_diagnose.runner.backends import get_backend
from gpu_dft_diagnose.runner.driver import run_single_point

if __name__ == "__main__":
    rec = run_single_point(alkane(3), "b3lyp", "def2-svp", True, get_backend("gpu"), "smoke")
    print(rec.to_row())
    print("stage timings:", rec.timings.as_dict())
```

- [ ] **Step 5: Manual GPU validation (on this RTX PRO 6000 box)**

Run:
```bash
uv sync --extra gpu --extra dev
uv run python scripts/gpu_smoke.py
```
Expected: a printed `RunRecord` row with `engine=gpu`, non-zero `n_bf`, populated stage timings. **If the cuda12x wheel fails to import on Blackwell/CUDA-13**, record the exact error and try the newest `gpu4pyscf-cuda12x` release; document the working version in `pyproject.toml`. This step is the one place the Blackwell/CUDA-13 risk is resolved.

- [ ] **Step 6: Commit**

```bash
git add gpu_dft_diagnose/runner/backends_gpu.py tests/test_gpu_backend.py scripts/gpu_smoke.py
git commit -m "feat: GPU4PySCF backend + import-guarded test + smoke script"
```

**M3 acceptance:** a ladder runs on the GPU box; per-stage GPU timings recorded (manual).

---

## Milestone M4 — analyze

### Task 12: Scaling fit

**Files:**
- Create: `gpu_dft_diagnose/analyze/scaling.py`
- Test: `tests/test_scaling.py`

**Interfaces:**
- Consumes: `numpy`.
- Produces: `ScalingFit(exponent: float, intercept: float, r2: float)`; `fit_scaling(sizes: list[float], times: list[float]) -> ScalingFit` (least-squares on `log(time)` vs `log(size)`; `size` here is `N_bf`). Requires ≥2 points; drops non-positive values.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_scaling.py
import math
from gpu_dft_diagnose.analyze.scaling import fit_scaling

def test_cubic_recovered():
    xs = [10, 20, 40, 80]
    ys = [3.0 * x ** 3 for x in xs]
    fit = fit_scaling(xs, ys)
    assert math.isclose(fit.exponent, 3.0, abs_tol=0.02)
    assert fit.r2 > 0.999

def test_linear_recovered():
    xs = [10, 20, 40, 80]
    ys = [5.0 * x for x in xs]
    fit = fit_scaling(xs, ys)
    assert math.isclose(fit.exponent, 1.0, abs_tol=0.02)

def test_drops_nonpositive():
    xs = [10, 20, 40]
    ys = [0.0, 8000.0, 64000.0]   # first point unusable (log 0)
    fit = fit_scaling(xs, ys)
    assert math.isclose(fit.exponent, 3.0, abs_tol=0.05)
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_scaling.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `scaling.py`**

```python
# gpu_dft_diagnose/analyze/scaling.py
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ScalingFit:
    exponent: float
    intercept: float
    r2: float


def fit_scaling(sizes, times) -> ScalingFit:
    pairs = [(s, t) for s, t in zip(sizes, times) if s > 0 and t > 0]
    if len(pairs) < 2:
        raise ValueError("need >= 2 positive (size, time) points")
    xs = np.log(np.array([p[0] for p in pairs], dtype=float))
    ys = np.log(np.array([p[1] for p in pairs], dtype=float))
    slope, intercept = np.polyfit(xs, ys, 1)
    pred = slope * xs + intercept
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return ScalingFit(exponent=float(slope), intercept=float(intercept), r2=r2)
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_scaling.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/analyze/scaling.py tests/test_scaling.py
git commit -m "feat: log-log scaling-exponent fit with R^2"
```

---

### Task 13: Amdahl ceilings

**Files:**
- Create: `gpu_dft_diagnose/analyze/amdahl.py`
- Test: `tests/test_amdahl.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `amdahl_ceiling(p: float) -> float` = `1/(1−p)`; `joint_ceiling(ps: Sequence[float]) -> float` = `1/(1−Σp)`. Both clamp `p` into `[0,1)`; a total `≥1` returns `math.inf`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_amdahl.py
import math
from gpu_dft_diagnose.analyze.amdahl import amdahl_ceiling, joint_ceiling

def test_worked_check():
    assert math.isclose(amdahl_ceiling(0.15), 1.1764705882, abs_tol=1e-6)

def test_half():
    assert math.isclose(amdahl_ceiling(0.5), 2.0, abs_tol=1e-9)

def test_approaches_infinity():
    assert amdahl_ceiling(0.999) > 100

def test_joint():
    assert math.isclose(joint_ceiling([0.3, 0.2]), 2.0, abs_tol=1e-9)

def test_total_ge_one_is_inf():
    assert joint_ceiling([0.6, 0.6]) == math.inf
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_amdahl.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `amdahl.py`**

```python
# gpu_dft_diagnose/analyze/amdahl.py
from __future__ import annotations
import math
from typing import Sequence


def amdahl_ceiling(p: float) -> float:
    p = max(0.0, min(float(p), 1.0))
    return math.inf if p >= 1.0 else 1.0 / (1.0 - p)


def joint_ceiling(ps: Sequence[float]) -> float:
    total = sum(max(0.0, float(p)) for p in ps)
    return math.inf if total >= 1.0 else 1.0 / (1.0 - total)
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_amdahl.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/analyze/amdahl.py tests/test_amdahl.py
git commit -m "feat: Amdahl ceilings (per-stage + joint)"
```

---

### Task 14: Classifier (fractions + A/B/C + kernel verdict + throughput)

**Files:**
- Create: `gpu_dft_diagnose/analyze/classifier.py`
- Test: `tests/test_classifier.py`

**Interfaces:**
- Consumes: `amdahl_ceiling`.
- Produces:
  - `stage_fractions(row: dict) -> dict[str,float]` — from a `RunRecord.to_row()` dict, `p_stage = t_stage / total_wall` for `jk,diag,xc,df,other` (sum ≈ 1, each ≥ 0).
  - `Diagnosis(disease: str, dominant_stage: str, dominant_fraction: float, ceiling: float, recommendation: str, kernel_verdict: str)`.
  - `classify(overall_exponent: float, fractions: dict[str,float], thresholds: dict) -> Diagnosis` — B if `exponent ≥ thresholds['b_exponent']`; else A with dominant stage; recommendation text per disease.
  - `kernel_worthiness(stage: str, p: float) -> str` — library-coverage-aware one-liner with the numeric ceiling.
  - `estimate_throughput(single_point_seconds: float, target_count: int, n_gpus: int = 1) -> dict` — C-hint estimator returning `{serial_hours, wall_hours_n_gpus, recommend_multi_gpu: bool}`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_classifier.py
import math
from gpu_dft_diagnose.analyze.classifier import (
    stage_fractions, classify, kernel_worthiness, estimate_throughput,
)

def test_stage_fractions_sum_to_one():
    row = {"total_wall": "10.0", "jk": "6.0", "diag": "2.0",
           "xc": "1.0", "df": "0.5", "other": "0.5"}
    fr = stage_fractions(row)
    assert math.isclose(sum(fr.values()), 1.0, abs_tol=1e-9)
    assert all(v >= 0 for v in fr.values())
    assert math.isclose(fr["jk"], 0.6, abs_tol=1e-9)

def test_classify_disease_B_on_steep_exponent():
    fr = {"jk": 0.5, "diag": 0.3, "xc": 0.1, "df": 0.05, "other": 0.05}
    d = classify(2.9, fr, {"b_exponent": 2.7})
    assert d.disease == "B"
    assert "scaling" in d.recommendation.lower()

def test_classify_disease_A_on_modest_exponent():
    fr = {"jk": 0.7, "diag": 0.15, "xc": 0.05, "df": 0.05, "other": 0.05}
    d = classify(2.1, fr, {"b_exponent": 2.7})
    assert d.disease == "A"
    assert d.dominant_stage == "jk"
    assert d.ceiling > 1.0

def test_kernel_worthiness_flags_library_stage():
    msg = kernel_worthiness("jk", 0.7)
    assert "not worth" in msg.lower()          # jk is library-covered

def test_kernel_worthiness_xc_low_ceiling():
    msg = kernel_worthiness("xc", 0.12)
    assert "1.1" in msg or "1.14" in msg       # ceiling ~1.14 shown

def test_estimate_throughput_recommends_multi_gpu():
    est = estimate_throughput(single_point_seconds=60.0, target_count=10000, n_gpus=8)
    assert est["serial_hours"] > est["wall_hours_n_gpus"]
    assert est["recommend_multi_gpu"] is True
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_classifier.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `classifier.py`**

```python
# gpu_dft_diagnose/analyze/classifier.py
from __future__ import annotations
from dataclasses import dataclass
from .amdahl import amdahl_ceiling

_STAGES = ("jk", "diag", "xc", "df", "other")
# Library coverage: stages a mature library already handles well.
_WELL_COVERED = {"jk", "diag"}          # avoid custom kernels
_PARTIAL = {"xc"}                        # possible but usually low ceiling


@dataclass(frozen=True)
class Diagnosis:
    disease: str
    dominant_stage: str
    dominant_fraction: float
    ceiling: float
    recommendation: str
    kernel_verdict: str


def stage_fractions(row: dict) -> dict[str, float]:
    total = float(row["total_wall"])
    if total <= 0:
        return {s: 0.0 for s in _STAGES}
    return {s: max(0.0, float(row[s])) / total for s in _STAGES}


def kernel_worthiness(stage: str, p: float) -> str:
    ceiling = amdahl_ceiling(p)
    if stage in _WELL_COVERED:
        return (f"{stage}: p={p:.2f}, Amdahl ceiling {ceiling:.2f}x. A mature library "
                f"already covers this — a custom kernel is NOT worth it.")
    if stage in _PARTIAL:
        return (f"{stage}: p={p:.2f}, Amdahl ceiling {ceiling:.2f}x. Grid XC eval is only "
                f"partially library-covered; a kernel is possible but the ceiling is low — "
                f"likely not worth it.")
    return (f"{stage}: p={p:.2f}, Amdahl ceiling {ceiling:.2f}x. Remainder stage; investigate "
            f"what it contains before targeting it.")


def classify(overall_exponent: float, fractions: dict, thresholds: dict) -> Diagnosis:
    dominant = max(fractions, key=fractions.get)
    p = fractions[dominant]
    ceiling = amdahl_ceiling(p)
    verdict = kernel_worthiness(dominant, p)
    b_exp = thresholds.get("b_exponent", 2.7)
    if overall_exponent >= b_exp:
        rec = (f"Disease B (N^{overall_exponent:.2f} blow-up): lower the SCALING — "
               f"linear-scaling DFT; sparse kernels only if the system is gapped.")
        return Diagnosis("B", dominant, p, ceiling, rec, verdict)
    # Disease A: single-point slow, modest exponent, dominant stage library-covered.
    rec = (f"Disease A (single-point slow, exponent {overall_exponent:.2f}): use a CHEAPER "
           f"method / RI / COSX. Dominant stage '{dominant}' has Amdahl ceiling {ceiling:.2f}x "
           f"— custom kernels are Amdahl-limited here.")
    return Diagnosis("A", dominant, p, ceiling, rec, verdict)


def estimate_throughput(single_point_seconds: float, target_count: int,
                        n_gpus: int = 1) -> dict:
    serial_hours = single_point_seconds * target_count / 3600.0
    wall_hours = serial_hours / max(1, n_gpus)
    return {
        "serial_hours": serial_hours,
        "wall_hours_n_gpus": wall_hours,
        "n_gpus": n_gpus,
        "recommend_multi_gpu": serial_hours > 1.0 and n_gpus > 1,
        "note": ("Disease C (too many calculations): throughput via multi-GPU "
                 "embarrassingly-parallel dispatch; custom kernels do not help."),
    }
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_classifier.py -v`
Expected: PASS (6 passed). Note `amdahl_ceiling(0.12) = 1.136…`, so the `xc` test's `"1.1"` substring matches.

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/analyze/classifier.py tests/test_classifier.py
git commit -m "feat: A/B/C disease classifier + kernel-worthiness + throughput estimator"
```

**M4 acceptance:** synthetic-data tests pass; classifier returns A/B/C on real ladder outputs.

---

## Milestone M5 — report + CLI

### Task 15: CSV writer/reader

**Files:**
- Create: `gpu_dft_diagnose/report/csv.py`
- Test: `tests/test_csv.py`

**Interfaces:**
- Consumes: `RunRecord`.
- Produces: `write_csv(records: list[RunRecord], path)` (header = `RunRecord.FIELDS`, one row per record); `read_rows(path) -> list[dict]` (list of str-valued dicts).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_csv.py
from gpu_dft_diagnose.runner.records import StageTimings, RunRecord
from gpu_dft_diagnose.report.csv import write_csv, read_rows

def _rec(label, n_bf, total):
    return RunRecord(
        label=label, formula="C2H6", size=1, n_atom=8, n_bf=n_bf, functional="pbe",
        basis="def2-svp", df_on=False, total_wall=total,
        timings=StageTimings(total * 0.6, total * 0.2, total * 0.1, 0.0, total * 0.1),
        scf_iters=8, energy=-79.5, peak_mem_mb=100.0, engine="cpu",
        engine_version="pyscf-2.6", pyscf_version="2.6", gpu_model="none",
        timestamp="t0")

def test_roundtrip(tmp_path):
    p = tmp_path / "results.csv"
    write_csv([_rec("a", 30, 2.0), _rec("b", 60, 4.0)], p)
    rows = read_rows(p)
    assert len(rows) == 2
    assert rows[0]["label"] == "a"
    assert rows[1]["n_bf"] == "60"
    assert set(rows[0].keys()) == set(RunRecord.FIELDS)
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_csv.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `csv.py`**

```python
# gpu_dft_diagnose/report/csv.py
from __future__ import annotations
import csv
from pathlib import Path
from gpu_dft_diagnose.runner.records import RunRecord


def write_csv(records, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RunRecord.FIELDS)
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_row())


def read_rows(path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_csv.py -v`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/report/csv.py tests/test_csv.py
git commit -m "feat: results.csv writer/reader"
```

---

### Task 16: Markdown report

**Files:**
- Create: `gpu_dft_diagnose/report/markdown.py`
- Test: `tests/test_markdown.py`

**Interfaces:**
- Consumes: `read_rows` output (list of str-dicts), `fit_scaling`, `stage_fractions`, `classify`, `amdahl_ceiling`, `estimate_throughput`.
- Produces:
  - `build_report(rows: list[dict], thresholds: dict, target_count: int | None = None, n_gpus: int = 1) -> str` — deterministic Markdown: headline diagnosis first, then per-functional scaling table, fitted exponents, stage-fraction + Amdahl table, GPU-vs-CPU speedup (if both engines present), optional C-hint. Groups rows by `functional`; fits total-time exponent per functional against `n_bf`; picks the largest-`n_bf` row per functional for fractions/diagnosis.
  - `write_markdown(text: str, path)`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_markdown.py
from gpu_dft_diagnose.report.markdown import build_report

def _row(fn, n_bf, total, jk):
    return {"functional": fn, "basis": "def2-svp", "label": f"x{n_bf}",
            "size": str(n_bf // 10), "n_bf": str(n_bf), "n_atom": "8",
            "total_wall": str(total), "jk": str(jk), "diag": str(total * 0.1),
            "xc": str(total * 0.1), "df": "0.0",
            "other": str(total - jk - total * 0.2), "scf_iters": "8",
            "engine": "gpu"}

def test_report_has_headline_and_tables():
    rows = [_row("b3lyp", 30, 1.0, 0.7), _row("b3lyp", 60, 8.0, 5.6),
            _row("b3lyp", 120, 64.0, 44.8)]
    md = build_report(rows, {"b_exponent": 2.7})
    assert "# " in md                       # has a title
    assert "Diagnosis" in md
    assert "Amdahl" in md
    assert "b3lyp" in md
    assert "exponent" in md.lower()

def test_report_deterministic():
    rows = [_row("pbe", 30, 1.0, 0.3), _row("pbe", 60, 8.0, 2.4),
            _row("pbe", 120, 64.0, 19.2)]
    assert build_report(rows, {"b_exponent": 2.7}) == build_report(rows, {"b_exponent": 2.7})

def test_report_flags_disease_B_for_cubic():
    rows = [_row("pbe", 30, 1.0, 0.3), _row("pbe", 60, 8.0, 2.4),
            _row("pbe", 120, 64.0, 19.2)]     # exact N^3
    md = build_report(rows, {"b_exponent": 2.7})
    assert "Disease B" in md
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_markdown.py -v`
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `markdown.py`**

```python
# gpu_dft_diagnose/report/markdown.py
from __future__ import annotations
from gpu_dft_diagnose.analyze.scaling import fit_scaling
from gpu_dft_diagnose.analyze.classifier import (
    stage_fractions, classify, estimate_throughput,
)
from gpu_dft_diagnose.analyze.amdahl import amdahl_ceiling

_STAGES = ("jk", "diag", "xc", "df", "other")


def _by_functional(rows):
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["functional"], []).append(r)
    for fn in groups:
        groups[fn].sort(key=lambda r: float(r["n_bf"]))
    return dict(sorted(groups.items()))


def build_report(rows, thresholds, target_count=None, n_gpus=1) -> str:
    groups = _by_functional(rows)
    lines: list[str] = ["# gpu-dft-diagnose report", ""]

    # Headline diagnosis from the functional/size with the largest n_bf overall.
    all_sorted = sorted(rows, key=lambda r: float(r["n_bf"]))
    biggest = all_sorted[-1]
    fn_big = biggest["functional"]
    fit_big = fit_scaling([float(r["n_bf"]) for r in groups[fn_big]],
                          [float(r["total_wall"]) for r in groups[fn_big]])
    fr_big = stage_fractions(biggest)
    diag = classify(fit_big.exponent, fr_big, thresholds)
    lines += [
        "## Diagnosis",
        "",
        f"- **Disease {diag.disease}** — {diag.recommendation}",
        f"- Fitted total-time exponent (`{fn_big}`): "
        f"**{fit_big.exponent:.2f}** (R²={fit_big.r2:.3f})",
        f"- Dominant stage: **{diag.dominant_stage}** "
        f"(fraction {diag.dominant_fraction:.2f}), Amdahl ceiling "
        f"**{diag.ceiling:.2f}×**",
        f"- Kernel verdict: {diag.kernel_verdict}",
        "",
    ]

    # Per-functional scaling tables + exponents.
    for fn, grp in groups.items():
        lines += [f"## Scaling — {fn}", "",
                  "| N_bf | total | jk | diag | xc | df | other | SCF it |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in grp:
            lines.append(
                f"| {r['n_bf']} | {float(r['total_wall']):.3g} | "
                f"{float(r['jk']):.3g} | {float(r['diag']):.3g} | "
                f"{float(r['xc']):.3g} | {float(r['df']):.3g} | "
                f"{float(r['other']):.3g} | {r['scf_iters']} |")
        fit = fit_scaling([float(r["n_bf"]) for r in grp],
                          [float(r["total_wall"]) for r in grp])
        lines += ["", f"Fitted exponent: **{fit.exponent:.2f}** "
                      f"(R²={fit.r2:.3f})", ""]

        # Stage fraction + Amdahl at the largest size for this functional.
        big = grp[-1]
        fr = stage_fractions(big)
        lines += [f"### Stage fractions & Amdahl ceilings — {fn} "
                  f"(N_bf={big['n_bf']})", "",
                  "| stage | fraction p | Amdahl ceiling 1/(1−p) |",
                  "|---|---|---|"]
        for s in _STAGES:
            lines.append(f"| {s} | {fr[s]:.3f} | {amdahl_ceiling(fr[s]):.2f}× |")
        lines.append("")

    # GPU-vs-CPU speedup if both engines are present.
    engines = {r.get("engine") for r in rows}
    if {"cpu", "gpu"} <= engines:
        lines += _speedup_section(rows)

    # Optional Disease-C hint.
    if target_count:
        est = estimate_throughput(float(biggest["total_wall"]), target_count, n_gpus)
        lines += ["## Disease-C hint (throughput)", "",
                  f"- target_count = {target_count}, single-point ≈ "
                  f"{float(biggest['total_wall']):.3g}s",
                  f"- serial ≈ {est['serial_hours']:.1f} h; on {n_gpus} GPUs ≈ "
                  f"{est['wall_hours_n_gpus']:.1f} h",
                  f"- {est['note']}", ""]

    return "\n".join(lines)


def _speedup_section(rows) -> list[str]:
    out = ["## GPU-vs-CPU speedup", "",
           "| label | functional | basis | CPU s | GPU s | speedup |",
           "|---|---|---|---|---|---|"]
    def key(r):
        return (r["label"], r["functional"], r["basis"])
    cpu = {key(r): float(r["total_wall"]) for r in rows if r.get("engine") == "cpu"}
    gpu = {key(r): float(r["total_wall"]) for r in rows if r.get("engine") == "gpu"}
    for k in sorted(set(cpu) & set(gpu)):
        sp = cpu[k] / gpu[k] if gpu[k] > 0 else float("inf")
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | {cpu[k]:.3g} | "
                   f"{gpu[k]:.3g} | {sp:.1f}× |")
    out.append("")
    return out


def write_markdown(text: str, path) -> None:
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_markdown.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/report/markdown.py tests/test_markdown.py
git commit -m "feat: deterministic markdown report with headline diagnosis"
```

---

### Task 17: Plots (matplotlib-guarded)

**Files:**
- Create: `gpu_dft_diagnose/report/plots.py`
- Test: `tests/test_plots.py`

**Interfaces:**
- Consumes: `read_rows` output.
- Produces: `plot_scaling(rows, out_dir) -> str | None` (log-log total + per-stage vs `N_bf`, saved `scaling.png`) and `plot_stack(rows, out_dir) -> str | None` (stacked stage-fraction vs size, saved `stack.png`). Both return the file path, or `None` if matplotlib is unavailable (never raise).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_plots.py
import pytest
from gpu_dft_diagnose.report.plots import plot_scaling, plot_stack

plt = pytest.importorskip("matplotlib")   # skip if plots extra not installed

def _rows():
    return [{"functional": "pbe", "n_bf": str(n), "size": str(i + 1),
             "total_wall": str(float(n) ** 3 * 1e-4),
             "jk": str(float(n) ** 3 * 6e-5), "diag": "0.1", "xc": "0.1",
             "df": "0.0", "other": "0.1"}
            for i, n in enumerate((30, 60, 120))]

def test_plot_scaling_writes_file(tmp_path):
    path = plot_scaling(_rows(), tmp_path)
    assert path is not None and path.endswith(".png")
    assert (tmp_path / "scaling.png").exists()

def test_plot_stack_writes_file(tmp_path):
    path = plot_stack(_rows(), tmp_path)
    assert (tmp_path / "stack.png").exists()
```

- [ ] **Step 2: Run to verify fail (or skip if matplotlib absent)**

Run: `uv sync --extra plots --extra dev && uv run pytest tests/test_plots.py -v`
Expected: FAIL (ImportError of `plots` module). If matplotlib not installed, `2 skipped` — install the `plots` extra first as shown.

- [ ] **Step 3: Implement `plots.py`**

```python
# gpu_dft_diagnose/report/plots.py
from __future__ import annotations
from pathlib import Path

_STAGES = ("jk", "diag", "xc", "df", "other")


def _mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        return None


def plot_scaling(rows, out_dir):
    plt = _mpl()
    if plt is None:
        return None
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: float(r["n_bf"]))
    nbf = [float(r["n_bf"]) for r in rows]
    fig, ax = plt.subplots()
    ax.loglog(nbf, [float(r["total_wall"]) for r in rows], "o-", label="total")
    for s in _STAGES:
        ax.loglog(nbf, [max(1e-12, float(r[s])) for r in rows], ".--", label=s)
    ax.set_xlabel("N_bf"); ax.set_ylabel("wall time (s)")
    ax.legend(); ax.set_title("DFT scaling")
    path = out / "scaling.png"
    fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)
    return str(path)


def plot_stack(rows, out_dir):
    plt = _mpl()
    if plt is None:
        return None
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: float(r["n_bf"]))
    sizes = [float(r["n_bf"]) for r in rows]
    totals = [max(1e-12, float(r["total_wall"])) for r in rows]
    fracs = {s: [float(r[s]) / t for r, t in zip(rows, totals)] for s in _STAGES}
    fig, ax = plt.subplots()
    bottom = [0.0] * len(rows)
    for s in _STAGES:
        ax.bar(range(len(rows)), fracs[s], bottom=bottom, label=s)
        bottom = [b + f for b, f in zip(bottom, fracs[s])]
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([str(int(n)) for n in sizes])
    ax.set_xlabel("N_bf"); ax.set_ylabel("stage fraction")
    ax.legend(); ax.set_title("stage fraction vs size")
    path = out / "stack.png"
    fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)
    return str(path)
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_plots.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add gpu_dft_diagnose/report/plots.py tests/test_plots.py
git commit -m "feat: scaling + stacked-fraction plots (matplotlib-guarded)"
```

---

### Task 18: CLI + full pipeline integration

**Files:**
- Create: `gpu_dft_diagnose/cli.py`, `configs/ci_smoke.yaml`
- Test: `tests/test_cli_integration.py`

**Interfaces:**
- Consumes: `load_config`, `expand_matrix`, `LADDERS`, `get_backend`, `run_single_point`, `write_csv`, `read_rows`, `build_report`, `write_markdown`, `plot_scaling`, `plot_stack`.
- Produces: `main(argv: list[str] | None = None) -> int` with subcommands:
  - `run --config PATH --out DIR` → executes the matrix, writes `DIR/results.csv`.
  - `report --csv PATH --out DIR [--target-count N] [--n-gpus K]` → writes `DIR/results.md` + plots.
  - `analyze --csv PATH` → prints the headline diagnosis to stdout.

- [ ] **Step 1: Write failing integration test**

```python
# tests/test_cli_integration.py
from pathlib import Path
from gpu_dft_diagnose.cli import main

def test_full_pipeline_cpu(tmp_path):
    out = tmp_path / "out"
    rc = main(["run", "--config", "configs/ci_smoke.yaml", "--out", str(out)])
    assert rc == 0
    csv = out / "results.csv"
    assert csv.exists()
    rc2 = main(["report", "--csv", str(csv), "--out", str(out)])
    assert rc2 == 0
    md = (out / "results.md").read_text()
    assert "Diagnosis" in md
    assert "Disease" in md
```

- [ ] **Step 2: Create `configs/ci_smoke.yaml` (tiny, fast, CPU)**

```yaml
# configs/ci_smoke.yaml — minimal matrix for CI (seconds, CPU)
engine: cpu
ladders:
  alkane: [1, 2, 3]
functionals: [pbe]
bases: [sto-3g]
df_options: [false]
basis_spot_check: null
thresholds:
  b_exponent: 2.7
```

- [ ] **Step 3: Run to verify fail**

Run: `uv run pytest tests/test_cli_integration.py -v`
Expected: FAIL (ImportError of `cli.main`).

- [ ] **Step 4: Implement `cli.py`**

```python
# gpu_dft_diagnose/cli.py
from __future__ import annotations
import argparse, datetime as _dt
from pathlib import Path
from .runner.config import load_config, expand_matrix
from .runner.backends import get_backend
from .runner.driver import run_single_point
from .systems.ladders import LADDERS
from .report.csv import write_csv, read_rows
from .report.markdown import build_report, write_markdown
from .report.plots import plot_scaling, plot_stack


def _timestamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _cmd_run(args) -> int:
    cfg = load_config(args.config)
    backend = get_backend(cfg.engine)
    ts = _timestamp()
    records = []
    for job in expand_matrix(cfg):
        system = LADDERS[job["ladder"]](job["size"])
        rec = run_single_point(system, job["functional"], job["basis"],
                               job["df_on"], backend, ts)
        records.append(rec)
        print(f"ran {rec.label} {rec.functional}/{rec.basis} df={rec.df_on} "
              f"N_bf={rec.n_bf} total={rec.total_wall:.3g}s")
    out = Path(args.out)
    write_csv(records, out / "results.csv")
    print(f"wrote {out / 'results.csv'} ({len(records)} rows)")
    return 0


def _cmd_report(args) -> int:
    rows = read_rows(args.csv)
    thresholds = {"b_exponent": args.b_exponent}
    md = build_report(rows, thresholds, target_count=args.target_count,
                      n_gpus=args.n_gpus)
    out = Path(args.out)
    write_markdown(md, out / "results.md")
    plot_scaling(rows, out / "plots")
    plot_stack(rows, out / "plots")
    print(f"wrote {out / 'results.md'}")
    return 0


def _cmd_analyze(args) -> int:
    rows = read_rows(args.csv)
    md = build_report(rows, {"b_exponent": args.b_exponent})
    headline = md.split("## Scaling")[0]
    print(headline.strip())
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="gpu-dft-diagnose")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run"); pr.add_argument("--config", required=True)
    pr.add_argument("--out", default="out"); pr.set_defaults(fn=_cmd_run)

    pp = sub.add_parser("report"); pp.add_argument("--csv", required=True)
    pp.add_argument("--out", default="out")
    pp.add_argument("--target-count", type=int, default=None)
    pp.add_argument("--n-gpus", type=int, default=1)
    pp.add_argument("--b-exponent", type=float, default=2.7)
    pp.set_defaults(fn=_cmd_report)

    pa = sub.add_parser("analyze"); pa.add_argument("--csv", required=True)
    pa.add_argument("--b-exponent", type=float, default=2.7)
    pa.set_defaults(fn=_cmd_analyze)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Run to verify pass**

Run: `uv run pytest tests/test_cli_integration.py -v`
Expected: PASS (1 passed). Also run the whole suite: `uv run pytest -v` → all green.

- [ ] **Step 6: Commit**

```bash
git add gpu_dft_diagnose/cli.py configs/ci_smoke.yaml tests/test_cli_integration.py
git commit -m "feat: CLI (run/report/analyze) + full CPU pipeline integration test"
```

**M5 acceptance:** `results.md` shows the scaling table, exponents, Amdahl ceilings, and a clear diagnosis + recommendation.

---

### Task 19: README + real-run docs

**Files:**
- Create: `README.md`
- Test: none (docs) — verified by running the documented commands.

**Interfaces:** none.

- [ ] **Step 1: Write `README.md`**

Document: purpose (measure-first; A/B/C diseases and their mutually-exclusive cures; the hard rule that no kernel is written until the report shows large `p` + poor library coverage); install (`uv sync`, extras `gpu`/`plots`/`embed`); the CPU quickstart (`uv run gpu-dft-diagnose run --config configs/ci_smoke.yaml --out out` then `report`); the real GPU run (`uv sync --extra gpu`, `--config configs/default.yaml`, capture `nvidia-smi`); the encoded principles from the spec §11 (functional choice moves the bottleneck; `N_bf` not `N_atom`; don't fabricate stage splits → `other`; this harness only decides direction). Note the Blackwell/CUDA-13 caveat and the working `gpu4pyscf-cuda12x` version discovered in Task 11.

- [ ] **Step 2: Verify the documented CPU quickstart actually runs**

Run:
```bash
uv run gpu-dft-diagnose run --config configs/ci_smoke.yaml --out out
uv run gpu-dft-diagnose report --csv out/results.csv --out out
cat out/results.md | head -30
```
Expected: `out/results.md` exists and starts with the headline diagnosis.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: README with measure-first rationale + quickstart + GPU notes"
```

---

## Self-Review (spec coverage)

- G1 single-point + per-stage + iters + N_bf + N_atom + mem → Tasks 8, 10, 11 (record fields in Task 7). ✓
- G2 scaling exponent per-functional, GGA + hybrid → Tasks 9 (matrix has PBE+B3LYP), 12, 16. ✓
- G3 stage fractions + Amdahl (per-stage + joint) → Tasks 13, 14, 16. ✓
- G4 diagnosis A/B/C + dominant stage + ceiling + recommendation → Tasks 14, 16. ✓
- G5 CPU baseline + GPU-vs-CPU speedup → CPU backend Task 10, GPU Task 11, speedup section Task 16. ✓
- §4 three ladders (alkane/water/acene) with formula/geometry asserts → Tasks 4–6. ✓
- §5 configs (PBE+hybrid, SVP+TZVP, df on/off hybrid-only), versions/GPU model recorded → Tasks 7, 9, 10, 11. ✓
- §5 logger-parse timing with honest `other` → Task 8. ✓
- §6 kernel-worthiness verdict + C-hint throughput estimator → Task 14. ✓
- §7 csv + md + plots + per-run logs (verbose captured in `log_text`) → Tasks 15–16, 17. ✓
- §8 all listed unit/integration/property tests → Tasks 2–18 each ship their tests; timing-parse Task 8; classifier Task 14; stage_fraction Task 14; amdahl Task 13; scaling_fit Task 12; integration Tasks 10, 18. ✓
- §9 uv + deps + extras + CPU-only CI → Task 1, import-guards in Tasks 11, 17. ✓
- RDKit optional embedding: generators are analytical (Tasks 4–6). RDKit `embed=True` refiner is **deferred** — see note below.

**Deferred / conscious scope note:** the spec lists RDKit embedding as *optional*. The analytical generators fully satisfy every geometry test and every run without RDKit. The `embed=True` MMFF refiner is **not** implemented in this plan to keep the dependency optional and the tests deterministic; add it as a follow-up only if idealized geometries prove insufficient for a real diagnosis. This is the one intentional deviation from a spec "optional," and it does not affect any acceptance criterion.

**Type consistency check:** `StageTimings(jk,diag,xc,df,other)` used identically in Tasks 7, 8, 10, 15. `RunRecord.FIELDS`/`.to_row()` consumed by Tasks 15, 16. `stage_fractions(row)` consumes str-dict rows from `read_rows` in Tasks 14, 16. `fit_scaling(sizes, times)` signature identical in Tasks 12, 16. `get_backend`/`run_single_point` signatures identical in Tasks 10, 11, 18. ✓
