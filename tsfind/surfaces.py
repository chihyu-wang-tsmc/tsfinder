"""Potential-energy surfaces behind one interface: coordinates in, energy and gradient out.

Everything downstream — the drive, the refiner, the screen, the classifier — talks only to this
protocol, which is why swapping the learned surface for a better one costs a single line. It has
been swapped once already, and the replacement was 5x more accurate at our certified saddles.

Units are atomic: energy in Hartree, gradient in Hartree/Angstrom, coordinates in Angstrom.

**What each surface may be asked for.** Measured, not assumed (2026-08-06/07):

===================  ==========  ==========  ==============  =======================================
surface              geometry    dominant    eigenvalue      relative energies
                                 eigenvector counts
===================  ==========  ==========  ==============  =======================================
learned (esen/uma)   excellent   reliable    **unusable**    0.03-0.05 eV
learned (aimnet2)    good        reliable    **unusable**    0.16-0.27 eV
gfn2                 good        reliable    untested        0.14 eV
dft                  reference   reference   **reference**   reference
===================  ==========  ==========  ==============  =======================================

So a learned surface is never allowed to answer "is this a transition state" — that verdict comes
from a DFT Hessian, always. See `tsfind.certify`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

EV = 27.211386245988

#: THE acceptance standard. Single source of truth: every DFT surface, report and route section
#: derives from this. Vendor-confirmed 2026-08-25 (their stated PySCF recipe); changed from
#: b3lyp-d3(bj)/def2-tzvp on the project owner's decision 2026-08-26. Certificates do NOT transfer
#: across levels (demonstrated twice) -- changing this means re-certifying everything.
REFERENCE_LEVEL = dict(functional="wb97x", basis="6-311+g(d,p)", disp="d3bj", df=True)


def reference_label() -> str:
    return (f"{REFERENCE_LEVEL['functional']}+{REFERENCE_LEVEL['disp']}/"
            f"{REFERENCE_LEVEL['basis']}")


#: Surfaces the CLI accepts, cheapest-first within each class.
SURFACES = ("esen", "uma", "aimnet2", "gfn2", "dft")

#: Surfaces whose verdicts may be shipped. Deliberately a single entry.
REFERENCE_SURFACES = ("dft",)


@runtime_checkable
class PES(Protocol):
    def energy(self, x) -> float: ...
    def gradient(self, x) -> np.ndarray: ...


@dataclass
class SurfaceInfo:
    key: str
    label: str
    level: str
    is_reference: bool = False
    notes: str = ""
    extras: tuple[str, ...] = field(default_factory=tuple)


INFO = {
    "esen": SurfaceInfo(
        "esen", "eSEN-sm-conserving (OMol25)", "wB97M-V/def2-TZVPD",
        notes="best forces at our certified saddles (0.0067-0.0129 Ha/A); energy-conserving "
              "(forces are -grad E, required for saddle search)",
        extras=("fairchem-core",)),
    "uma": SurfaceInfo(
        "uma", "UMA-s-1p1 (OMol25)", "wB97M-V/def2-TZVPD",
        notes="best conformer ranking measured (0.031 eV max pairwise error)",
        extras=("fairchem-core", "HuggingFace access to facebook/UMA")),
    "aimnet2": SurfaceInfo(
        "aimnet2", "AIMNet2", "wB97M-D3",
        notes="the previous incumbent; superseded but dependency-light",
        extras=("aimnet2calc", "torch-cluster")),
    "gfn2": SurfaceInfo(
        "gfn2", "GFN2-xTB", "semi-empirical tight binding",
        notes="physics-based, extrapolates gracefully, native Si/Cl; second-best measured",
        extras=("tblite",)),
    "dft": SurfaceInfo(
        "dft", "wB97X+D3(BJ)/6-311+G(d,p)/RI", "wb97x+d3bj/6-311+g(d,p)", is_reference=True,
        notes="the arbiter (vendor-confirmed level, 2026-08-25); analytic Hessian with "
              "grid_response=True. The original b3lyp-d3(bj)/def2-tzvp certificates live in "
              "docs/results/data/",
        extras=("gpu4pyscf-cuda12x", "cupy")),
}


class _CachedSurface:
    """One-geometry memo. The drive and refiner ask for energy and gradient at the same point."""

    def __init__(self):
        self._key = None
        self._e = None
        self._g = None
        self.n_calls = 0

    def _remember(self, x, e, g):
        self._key = np.asarray(x, float).tobytes()
        self._e, self._g = e, g
        self.n_calls += 1

    def _cached(self, x):
        return self._key == np.asarray(x, float).tobytes()


#: Checkpoints shipped in this repository: model name -> (weights, atomic reference energies).
#: Anything not listed, or not present on disk, is downloaded from HuggingFace by fairchem.
BUNDLED_MODELS = {
    "esen-sm-conserving-all-omol": ("esen_sm_conserving_all.pt", "iso_atom_elem_refs.yaml"),
}
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def bundled_checkpoint(model: str) -> tuple[Path, Path] | None:
    """(weights, atom refs) for a model shipped under `models/`, or None if it is not there."""
    if model not in BUNDLED_MODELS:
        return None
    weights, refs = (MODELS_DIR / model / name for name in BUNDLED_MODELS[model])
    return (weights, refs) if weights.is_file() and refs.is_file() else None


def load_omol25_unit(model: str, device: str = "cuda"):
    """A fairchem predict unit: from the bundled checkpoint if there is one, else HuggingFace."""
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

    # Spelled out because no name works everywhere: fairchem-core 2.27 made this argument
    # mandatory and removed "default" in favour of "single_point"; earlier versions know only
    # "default". Both names mean exactly these values, so results do not depend on the version.
    settings = InferenceSettings(tf32=False, activation_checkpointing=True, merge_mole=False,
                                 compile=False, external_graph_gen=False,
                                 internal_graph_gen_version=2)
    bundled = bundled_checkpoint(model)
    if bundled is None:
        from fairchem.core import pretrained_mlip

        return pretrained_mlip.get_predict_unit(model, inference_settings=settings, device=device)

    from fairchem.core.units.mlip_unit import load_predict_unit
    from omegaconf import OmegaConf

    weights, refs = bundled
    return load_predict_unit(str(weights), inference_settings=settings, device=device,
                             atom_refs=OmegaConf.load(refs))


class OMol25Surface(_CachedSurface):
    """eSEN or UMA from the OMol25 family, via fairchem.

    Level is wB97M-V/def2-TZVPD, NOT the reference level, so absolute energies differ. Geometry
    and same-reaction conformer ordering are what this is used for; DFT certifies.
    """

    def __init__(self, symbols, model: str = "esen-sm-conserving-all-omol",
                 device: str = "cuda", charge: int = 0, spin: int = 1):
        super().__init__()
        from ase import Atoms
        from fairchem.core import FAIRChemCalculator

        unit = load_omol25_unit(model, device)
        try:
            self.calc = FAIRChemCalculator(unit, task_name="omol")
        except TypeError:                       # single-task checkpoints take no task name
            self.calc = FAIRChemCalculator(unit)
        self._Atoms = Atoms
        self.symbols = list(symbols)
        self.charge, self.spin = charge, spin
        self.name = model

    def _eval(self, x):
        if self._cached(x):
            return
        atoms = self._Atoms(symbols=self.symbols,
                            positions=np.asarray(x, float).reshape(-1, 3))
        atoms.info["charge"], atoms.info["spin"] = self.charge, self.spin
        atoms.calc = self.calc
        e = float(atoms.get_potential_energy()) / EV
        g = -np.asarray(atoms.get_forces(), float).reshape(-1) / EV
        self._remember(x, e, g)

    def energy(self, x) -> float:
        self._eval(x)
        return self._e

    def gradient(self, x) -> np.ndarray:
        self._eval(x)
        return self._g.copy()


class AIMNet2Surface(_CachedSurface):
    """AIMNet2 through its direct API.

    Deliberately not the ASE wrapper: that wrapper cached one force array for every geometry, and
    returned an identical 1.1244 Ha/A for a 26- and a 33-atom system before it was caught.
    """

    def __init__(self, symbols, model: str = "aimnet2", charge: float = 0.0):
        super().__init__()
        import torch
        from aimnet2calc import AIMNet2Calculator
        from ase.data import atomic_numbers

        self.torch = torch
        self.calc = AIMNet2Calculator(model)
        self.numbers = torch.tensor([atomic_numbers[s] for s in symbols], dtype=torch.long)
        self.q = torch.tensor([charge], dtype=torch.float64)
        self.name = model

    def _eval(self, x):
        if self._cached(x):
            return
        t = self.torch
        out = self.calc({"coord": t.tensor(np.asarray(x, float).reshape(-1, 3), dtype=t.float64),
                         "numbers": self.numbers, "charge": self.q}, forces=True)
        e = float(out["energy"].detach().cpu().item()) / EV
        g = -out["forces"].detach().cpu().numpy().reshape(-1) / EV
        self._remember(x, e, g)

    def energy(self, x) -> float:
        self._eval(x)
        return self._e

    def gradient(self, x) -> np.ndarray:
        self._eval(x)
        return self._g.copy()


class GFN2Surface(_CachedSurface):
    """GFN2-xTB via tblite. Physics-based, covers Z=1-86, so Si and Cl are native."""

    def __init__(self, symbols, charge: int = 0):
        super().__init__()
        from ase.data import atomic_numbers
        from tblite.interface import Calculator

        self._Calculator = Calculator
        self.numbers = np.array([atomic_numbers[s] for s in symbols])
        self.charge = charge
        self.name = "GFN2-xTB"

    def _eval(self, x):
        if self._cached(x):
            return
        from tsfind.geometry import BOHR

        calc = self._Calculator("GFN2-xTB", self.numbers,
                                np.asarray(x, float).reshape(-1, 3) / BOHR,
                                charge=float(self.charge))
        calc.set("verbosity", 0)
        res = calc.singlepoint()
        e = float(res.get("energy"))
        g = np.asarray(res.get("gradient"), float).reshape(-1) * BOHR   # Ha/Bohr -> Ha/A
        self._remember(x, e, g)

    def energy(self, x) -> float:
        self._eval(x)
        return self._e

    def gradient(self, x) -> np.ndarray:
        self._eval(x)
        return self._g.copy()


def make_surface(key: str, symbols, *, device: str = "cuda", charge: int = 0,
                 dft_backend: str = "gpu", max_cache: int = 8192):
    """Build a surface by key. Raises a actionable error when an optional dependency is missing."""
    key = key.lower()
    if key not in INFO:
        raise KeyError(f"unknown surface {key!r}; choose from {', '.join(SURFACES)}")
    try:
        if key == "dft":
            from atomistic_foundation.saddle.dft_pes import CachedDFTPES
            from ts_finder.method.backends import get_backend
            from ts_finder.method.config import MethodConfig

            cfg = MethodConfig(**REFERENCE_LEVEL)
            pes = CachedDFTPES(tuple(symbols), cfg, get_backend(dft_backend), max_cache=max_cache)
            pes.name = INFO["dft"].label
            return pes
        if key == "esen":
            return OMol25Surface(symbols, "esen-sm-conserving-all-omol", device, charge)
        if key == "uma":
            return OMol25Surface(symbols, "uma-s-1p1", device, charge)
        if key == "aimnet2":
            return AIMNet2Surface(symbols, charge=float(charge))
        if key == "gfn2":
            return GFN2Surface(symbols, charge=charge)
    except ImportError as exc:
        extras = ", ".join(INFO[key].extras)
        raise ImportError(
            f"surface {key!r} needs: {extras}\n  (missing: {exc.name})\n"
            f"  install with:  uv run --extra dev --extra gpu --with <package> …") from exc
    raise AssertionError("unreachable")


def scf_solves(pes) -> int | None:
    """How many reference solves a surface has spent, when it counts them (DFT does)."""
    for attr in ("scf_solves", "n_calls"):
        if hasattr(pes, attr):
            return int(getattr(pes, attr))
    return None
