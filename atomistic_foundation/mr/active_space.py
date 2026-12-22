"""AVAS auto-active-space selection + a cheap selection-stability proxy (boundary_margin).

AVAS reduces the active-space choice to "which valence AOs matter" (ao_labels). boundary_margin is
the smallest distance of any orbital's target-projection weight from the AVAS threshold: a small
margin means an orbital sits right at the inclusion boundary, so the space is unstable to the
threshold choice. This is a SELECTION-stability proxy, not a barrier-vs-space guarantee (see
mr/stability.py for the rigorous, expensive check).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ActiveSpace:
    n_elec: object            # AVAS returns a scalar int here (for UHF it uses alpha orbitals only);
                              # typed `object` so a future AVAS/(na,nb) return needs no schema change
    n_orb: int
    ao_labels: tuple
    threshold: float
    boundary_margin: float    # min|projection weight - threshold|; small => ambiguous selection


def select_active_space(mf, ao_labels, threshold: float = 0.2) -> ActiveSpace:
    from pyscf.mcscf import avas
    a = avas.AVAS(mf, list(ao_labels))
    a.threshold = threshold
    ncas, nelecas, _ = a.kernel()
    weights = np.concatenate([np.ravel(a.occ_weights), np.ravel(a.vir_weights)])
    margin = float(np.min(np.abs(weights - a.threshold))) if weights.size else 0.0
    return ActiveSpace(n_elec=nelecas, n_orb=int(ncas), ao_labels=tuple(ao_labels),
                       threshold=float(a.threshold), boundary_margin=margin)
