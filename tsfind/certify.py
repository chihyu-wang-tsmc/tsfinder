"""Stage 3 — DFT acceptance. The only stage allowed to claim anything.

Three rules, each bought with a retraction:

1. **A transition state means `n_negative == 1` from a Hessian.** Force convergence is not
   stationarity: on 26-33 atom systems with soft torsions, `fmax < 0.006` is satisfied 0.8-1.1 eV
   above the floor of a shallow valley. Four of four intermediates in a delivered report were
   accepted on a converged force alone, and none of them was a species.
2. **A minimum means `n_negative == 0`**, on exactly the same footing.
3. **Connectivity is read on RELAXED landings.** A distance threshold applied to a geometry still
   on a slope once rejected a real transition state by 0.01 A.

The analytic Hessian needs `grid_response=True` (the backend sets it): with a fixed integration grid
the DFT energy is not translation-invariant, and second derivatives cannot annihilate the
translation vectors — that defect produced 16 spurious negative modes at 26 atoms and cost this
project nine days and an incorrect upstream bug report.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tsfind.geometry import EV, fingerprint
from tsfind.modes import ModeDirection, describe_mode

#: Refinement tolerance for acceptance. The drive stage's looser 0.02 leaves barriers 0.01-0.09 eV
#: high; continuing the same refinement to 0.005 costs 1-2 steps and closes it to <= 0.011 eV.
ACCEPT_FMAX = 0.005


@dataclass
class Certificate:
    """What a shipped number is allowed to rest on."""

    x: np.ndarray
    energy: float                       # Hartree
    n_negative: int
    fmax: float
    vib: np.ndarray
    hessian_source: str
    refine_steps: int
    scf_solves: int | None
    fingerprint: list[float]
    is_transition_state: bool
    is_minimum: bool
    connects: bool | None = None
    irc: list[dict] = field(default_factory=list)
    barrier_eV: float | None = None
    reference: str = ""
    #: What each negative mode moves, strongest first. Reported, never part of the verdict; empty
    #: when the reaction is unknown (nothing says which bonds should move) or there is no such mode.
    directions: list[ModeDirection] = field(default_factory=list)

    def summary(self) -> str:
        kind = ("transition state" if self.is_transition_state else
                "minimum" if self.is_minimum else f"index-{self.n_negative} saddle")
        bar = f", barrier {self.barrier_eV:+.3f} eV vs {self.reference}" if self.barrier_eV is not None else ""
        conn = "" if self.connects is None else (
            ", IRC connects the reaction" if self.connects else ", IRC does NOT connect")
        way = "" if not self.directions else (
            " along the reaction" if self.directions[0].along_reaction else
            " NOT along the reaction")
        return (f"{kind}: n_negative={self.n_negative}, fmax={self.fmax:.4f}, "
                f"mode {self.vib[0]:+.4f}{way} ({self.hessian_source}){bar}{conn}")


def classify(pes, x, rx=None, *, fmax_tol: float = 0.05, log=print) -> Certificate:
    """Classify a geometry. No refinement, no assumptions — just the Hessian verdict.

    With `rx`, also say which way each negative mode moves the reaction's bonds. That is a report
    and a warning: it does not touch the verdict.
    """
    from atomistic_foundation.saddle.verify import classify_stationary_point
    from tsfind.surfaces import scf_solves

    sp = classify_stationary_point(pes, x, fmax_tol=fmax_tol)
    e = float(pes.energy(x))
    cert = Certificate(
        x=np.asarray(x, float), energy=e, n_negative=int(sp.n_negative), fmax=float(sp.fmax),
        vib=np.asarray(sp.vib_eigenvalues), hessian_source=str(sp.hessian_source),
        refine_steps=0, scf_solves=scf_solves(pes),
        fingerprint=fingerprint(x, rx.fingerprint_pairs) if rx else [],
        is_transition_state=(sp.n_negative == 1), is_minimum=(sp.n_negative == 0),
        directions=[describe_mode(rx, x, v, lam)
                    for v, lam in zip(sp.negative_modes, sp.vib_eigenvalues)] if rx else [],
    )
    if not sp.is_stationary:
        log(f"  WARNING: fmax {sp.fmax:.4f} exceeds {fmax_tol} — this is not a stationary point, "
            f"so the index below describes a point on a slope")
    for d in cert.directions:
        log(f"  {d.text()}")
    stray = sum(not d.along_reaction for d in cert.directions)
    if cert.is_transition_state and stray:
        log("  WARNING: index 1, but this is not the reaction's motion — it looks like the saddle "
            "of something else (a group on its rotational barrier, a conformer flip). The verdict is "
            "unchanged; confirm connectivity on DFT (tsfind certify --irc always) before using its "
            "barrier")
    elif stray:
        log(f"  negative modes that are not the reaction: {stray} of {cert.n_negative}. If one is "
            f"a rotating group, settle it and re-certify (research/study/p17b_rotor.py)")
    return cert


def accept(pes, x0, rx=None, *, fmax: float = ACCEPT_FMAX, max_steps: int = 12,
           checkpoint=None, tag: str = "", log=print) -> Certificate:
    """Refine a candidate on the reference surface, then certify it.

    From a learned-surface landing this converges in 1-2 steps; it is an acceptance, not a search.
    """
    from atomistic_foundation.saddle.refine import refine_saddle

    cached = checkpoint.get(f"cert_x_{tag}") if checkpoint else None
    if cached is not None:
        x, steps = cached, int(checkpoint.get(f"cert_steps_{tag}") or 0)
        log(f"  [{tag}] resumed from checkpoint ({steps} refine steps)")
    else:
        res = refine_saddle(pes, np.asarray(x0, float).reshape(-1), fmax_tol=fmax,
                            max_steps=max_steps, hessian_recompute=5, use_analytic=True)
        x, steps = res.x, int(res.steps)
        if checkpoint:
            checkpoint.put(f"cert_x_{tag}", x, f"cert_steps_{tag}", steps)
        log(f"  [{tag}] refine: {'converged' if res.converged else 'NOT converged'} in {steps} "
            f"steps, fmax={res.fmax:.4f}")
    cert = classify(pes, x, rx, log=log)
    cert.refine_steps = steps
    return cert


def irc(pes, rx, x, *, step: float = 0.30, fmax: float = 0.006, max_iter: int = 500,
        checkpoint=None, tag: str = "", log=print) -> tuple[bool, list[dict]]:
    """DFT connectivity check on relaxed landings either side of the reaction mode.

    The landings are saved when a checkpoint is given. They are the evidence the connectivity
    verdict rests on, and this project's rule is that anything a claim rests on gets archived — a
    verdict whose landing was thrown away cannot be re-examined when it is later disputed, which is
    exactly the situation reaction 6 is in.
    """
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import _projected_modes
    from tsfind.ensemble import _side_class

    H = np.asarray(pes.hessian(x)) if hasattr(pes, "hessian") else None
    if H is None:
        from atomistic_foundation.saddle.verify import _fd_hessian
        H = _fd_hessian(pes, x, 0.01)
    lam, V, Q = _projected_modes(H, x)
    v = Q @ V[:, 0]
    v /= np.linalg.norm(v)
    scale = step / float(np.max(np.linalg.norm(v.reshape(-1, 3), axis=1)))

    sides = []
    for sign, name in ((+1.0, "fwd"), (-1.0, "rev")):     # `name` — `tag` names the candidate
        res = fire_minimize(pes, x + sign * scale * v, fmax_tol=fmax, max_iter=max_iter)
        made, intact = _side_class(rx, res.x)
        sides.append(dict(direction=name, energy=float(res.energy), made=bool(made),
                          intact=bool(intact), converged=bool(res.converged),
                          iterations=int(res.iterations),
                          fingerprint=fingerprint(res.x, rx.fingerprint_pairs)))
        if checkpoint is not None:
            checkpoint.put(f"irc_{tag}_{name}", res.x, f"irc_{tag}_{name}_e", float(res.energy))
        log(f"  IRC {name}: {sides[-1]['fingerprint']} made={made} intact={intact}"
            f"{'' if res.converged else '  (NOT converged — verdict is provisional)'}")
    connects = any(s["made"] for s in sides) and any(s["intact"] for s in sides)
    return connects, sides


#: Certify the leader plus everyone within this many eV of it. The best surface measured has a
#: maximum pairwise ranking error of 0.055 eV, so a band of 0.06 leaves a 0.005 eV margin — on the
#: one real case it decided, the gap was 0.0600000000000001 against a 0.06 threshold, i.e. a coin
#: flip. This project has already retracted one result that turned on 0.01 A, so the band carries
#: real margin instead: an extra certification costs ~700 s, a wrong conformer costs a wrong number.
DEFAULT_ERROR_BAND = 0.08


def select_for_certification(cands, *, error_band: float = DEFAULT_ERROR_BAND,
                             max_n: int = 3) -> list:
    """How many ranked candidates DFT should certify.

    The learned surface's ranking error (0.03-0.05 eV on the best surface measured) is the same size
    as the conformer gaps that decide a champion (0.04-0.2 eV), so the leader is not automatically
    the answer. Certify the leader plus everyone inside the band; see `DEFAULT_ERROR_BAND`.
    """
    ranked = [c for c in cands if np.isfinite(c.barrier)]
    if not ranked:
        return []
    best = ranked[0].barrier
    return [c for c in ranked if c.barrier - best <= error_band][:max_n]


def barrier_eV(ts_energy: float, reference_energy: float) -> float:
    return float((ts_energy - reference_energy) * EV)
