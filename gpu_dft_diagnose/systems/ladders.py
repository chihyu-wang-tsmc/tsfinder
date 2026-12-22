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


_CC_AR = 1.40    # aromatic C-C bond length, Angstrom
_CH_AR = 1.09    # aromatic C-H bond length, Angstrom


def acene(n_rings: int) -> System:
    """Linear acene C_{4r+2}H_{2r+4}: r ortho-fused aromatic (benzene) rings.

    Exact hexagonal lattice, built from r+1 vertical "rung" columns (the
    ring-fusion edges shared by adjacent hexagons) plus r top and r bottom
    zig-zag cap carbons (one per ring). Every carbon-carbon bond in this
    lattice has length exactly _CC_AR. A carbon is capped with an in-plane H
    (pointing radially outward from the molecular centroid) whenever it has
    fewer than 3 carbon neighbors within a 1.5*_CC_AR cutoff; internal
    ring-fusion carbons (3 carbon neighbors) get none.
    """
    if n_rings < 1:
        raise ValueError("acene n_rings must be >= 1")
    r = n_rings
    a = _CC_AR
    d = math.sqrt(3.0) * a       # spacing between adjacent rung columns
    half = a / 2.0
    carbons: list[tuple[float, float]] = []
    for j in range(r + 1):
        x = (j - 0.5) * d
        carbons.append((x, half))     # top of rung column j
        carbons.append((x, -half))    # bottom of rung column j
    for i in range(r):
        xc = i * d
        carbons.append((xc, a))       # top zig-zag cap of ring i
        carbons.append((xc, -a))      # bottom zig-zag cap of ring i

    def c_neighbors(idx: int) -> int:
        cx, cy = carbons[idx]
        return sum(
            1 for j, (ox, oy) in enumerate(carbons)
            if j != idx and math.hypot(cx - ox, cy - oy) < 1.5 * a
        )

    cx_mean = sum(c[0] for c in carbons) / len(carbons)
    cy_mean = sum(c[1] for c in carbons) / len(carbons)
    atoms: list[Atom] = [("C", x, y, 0.0) for x, y in carbons]
    for idx, (cx, cy) in enumerate(carbons):
        if c_neighbors(idx) < 3:
            ux, uy = cx - cx_mean, cy - cy_mean
            norm = math.hypot(ux, uy) or 1.0
            atoms.append(("H", cx + _CH_AR * ux / norm, cy + _CH_AR * uy / norm, 0.0))
    return System(label=f"acene_r{r}", size=r, atoms=tuple(atoms))


LADDERS = {"alkane": alkane, "water": water_cluster, "acene": acene}
