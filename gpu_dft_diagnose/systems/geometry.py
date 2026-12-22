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
