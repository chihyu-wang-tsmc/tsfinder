"""tsfind — certified transition-state search for vendor-scale organosilicon reactions.

The pipeline in one sentence: a learned potential does all the exploring and claims nothing, and a
DFT Hessian decides what is true.

    endpoints ──► drive (NN) ──┐
                               ├──► DFT acceptance ──► certified TS + barrier
    mapped SMILES ──► ensemble ┘
                      (RitS + NN)

Every stage writes to a run directory and can be resumed. Nothing that a shipped number depends on
is left uncertified: a transition state means `n_negative == 1` from an analytic Hessian, a minimum
means `n_negative == 0`, and both are checked rather than assumed.

Entry point: `tsfind.cli` (installed as the `tsfind` command). Library entry points are
`tsfind.run.run_pipeline` and the per-stage functions in `drive`, `ensemble` and `certify`.
"""
from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
