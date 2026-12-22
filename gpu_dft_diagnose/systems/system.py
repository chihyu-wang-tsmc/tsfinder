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
