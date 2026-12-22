"""run_scf orchestration: INV-1 guard + robustness-ladder walk. Never masks non-convergence."""
from __future__ import annotations
from dataclasses import replace
from ..io.species import Species
from .config import MethodConfig
from .robustness import build_ladder
from .backends import Backend, ScfResult


def run_scf(species: Species, cfg: MethodConfig, backend: Backend) -> ScfResult:
    # INV-1: open-shell must be UKS.
    if species.mult > 1 and cfg.uks is False:
        raise ValueError("INV-1: open-shell (mult>1) requires UKS, not RKS/RHF")
    ladder = build_ladder(cfg.robustness)
    tried: list[str] = []
    last: ScfResult | None = None
    for strat in ladder:
        res = backend.attempt_scf(species, cfg, strat)
        tried.append(strat.name)
        last = res
        if res.converged:
            return replace(res, escalations=tuple(tried))
    # Ladder exhausted — return the last attempt, honestly flagged not-converged.
    return replace(last, converged=False, escalations=tuple(tried))
