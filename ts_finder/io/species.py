"""Species + INV-1 parity->multiplicity. Engine-agnostic: NO pyscf import."""
from __future__ import annotations
from dataclasses import dataclass

Atom = tuple[str, float, float, float]

_Z = {
    "H":1,"He":2,"Li":3,"Be":4,"B":5,"C":6,"N":7,"O":8,"F":9,"Ne":10,
    "Na":11,"Mg":12,"Al":13,"Si":14,"P":15,"S":16,"Cl":17,"Ar":18,
    "K":19,"Ca":20,"Br":35,"I":53,
}


def electron_count(atoms, charge: int) -> int:
    return sum(_Z[s] for s, *_ in atoms) - charge


def multiplicity_from_parity(atoms, charge: int, pin: int | None = None) -> int:
    """Odd electrons -> even multiplicity (min doublet); even -> odd (min singlet).

    A pin of the wrong parity is a hard error (INV-1). Returns the minimum valid
    multiplicity when pin is None.
    """
    ne = electron_count(atoms, charge)
    odd = ne % 2 == 1
    if pin is not None:
        if pin < 1:
            raise ValueError("multiplicity must be >= 1")
        if odd and pin % 2 == 1:
            raise ValueError(f"odd electron count ({ne}) requires even multiplicity, got {pin}")
        if (not odd) and pin % 2 == 0:
            raise ValueError(f"even electron count ({ne}) requires odd multiplicity, got {pin}")
        return pin
    return 2 if odd else 1


def requires_uks(mult: int) -> bool:
    return mult > 1


@dataclass(frozen=True)
class Species:
    charge: int
    atoms: tuple[Atom, ...]
    mult: int

    def __post_init__(self):
        # Validate mult against parity — makes an odd-electron singlet impossible (INV-1).
        multiplicity_from_parity(self.atoms, self.charge, pin=self.mult)

    @property
    def n_atom(self) -> int:
        return len(self.atoms)

    @property
    def n_elec(self) -> int:
        return electron_count(self.atoms, self.charge)

    @property
    def spin(self) -> int:
        return self.mult - 1

    def pyscf_atom(self) -> str:
        return "; ".join(f"{s} {x} {y} {z}" for s, x, y, z in self.atoms)
