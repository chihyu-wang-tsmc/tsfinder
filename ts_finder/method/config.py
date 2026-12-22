"""Method configuration. Pure — no pyscf import."""
from __future__ import annotations
from dataclasses import dataclass, field

# Basis families known to cover Si (Z=14). Conservative allowlist.
_SI_BASES = ("def2", "sto-3g", "6-31g", "6-311g", "6-31+g", "6-311+g", "6-311++g", "pcseg", "ma-def2")


def basis_covers_si(basis: str) -> bool:
    b = basis.lower()
    return any(b.startswith(p) or b == p for p in _SI_BASES)


@dataclass(frozen=True)
class RobustnessConfig:
    max_cycle: int = 200
    init_guess: str = "sap"      # superposition of atomic potentials
    try_project: bool = True     # small-basis -> target-basis density projection step


@dataclass(frozen=True)
class MethodConfig:
    # Defaults = the acceptance standard (tsfind.surfaces.REFERENCE_LEVEL is the authority;
    # these mirror it so a bare MethodConfig() cannot silently resurrect the pre-2026-08 level).
    functional: str = "wb97x"
    basis: str = "6-311+g(d,p)"
    aux_basis: str | None = None      # None -> pyscf auto-picks the matching RI aux
    df: bool = True                   # RI ON by default (the diagnosis's free win)
    uks: bool | None = None           # None -> auto from Species.mult
    disp: str | None = None           # dispersion correction via mf.disp (e.g. "d3bj"); None = off
    robustness: RobustnessConfig = field(default_factory=RobustnessConfig)
