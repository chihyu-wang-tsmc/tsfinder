"""Stage 2 — the conformer ensemble: refine every candidate, screen on connectivity, rank.

This stage is not optional. Single-conformer barriers are **upper bounds**: across this family they
overestimated by 0.20-0.47 eV, which is orders of magnitude in rate at process temperature. One
reaction's true transition state was found *only* here, because the drive stage lands on an
index-2 candidate for it.

The screen is what makes the stage work, and it is not a ranking. Reaction 6 offers a certified
`n_negative = 1` saddle at a **lower** barrier than the true transition state (+0.873 vs +0.892 eV)
whose relaxations both fall to the product side — it connects nothing. Ranking by energy ships it;
only connectivity rejects it.

**Known limit, and it is the one failure the acceptance step does not catch cheaply.** The screen
displaces along the dominant Hessian mode, so it needs that mode to be resolvable. When the true
mode is near-flat (-0.0124 Ha/A^2 in one measured case) the learned surfaces report -0.0045 and
-0.0496 — noise — and the verdict becomes arbitrary. Every *correct* verdict measured so far had
|lambda_1| >~ 0.05; the single wrong one had 0.0045. `min_mode` implements that guard: below it the
candidate is marked `unresolved` and sent to DFT for connectivity rather than screened here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tsfind.geometry import EV, distances, fingerprint
from tsfind.modes import ModeDirection, describe_mode

#: A bond counts as made below this multiple of the summed covalent radii.
FORMED_FACTOR = 1.30
#: A bond counts as still intact below this multiple. Slightly looser: breaking bonds stretch first.
INTACT_FACTOR = 1.45
#: Dominant-mode magnitude (Ha/A^2) below which the NN screen is not trusted. See module docstring.
MIN_RESOLVABLE_MODE = 0.05
#: Fallback ceiling (eV) when the reaction energy is unknown. When it IS known, the bounds are
#: physical, not stylistic: a transition state cannot lie below the product asymptote, and for an
#: endothermic reaction the ceiling must sit ABOVE the endothermicity. Batch 2's dehydrocoupling
#: (+2.36 eV endothermic) caught the old fixed 3.0 eV cap discarding every plausible candidate
#: while soft sub-asymptote junk sailed through.
MAX_PLAUSIBLE_BARRIER = 3.0
#: Floor = dE - this margin. The floor is PHYSICS (no TS below the product asymptote) softened by
#: a surface-error allowance; violating it means the candidate cannot connect the reaction.
BARRIER_MARGIN = 1.5
#: Ceiling = max(fallback, dE + this margin). The ceiling is NOT physics -- it is a junk guard, and
#: its margin is the largest reverse barrier considered credible. Uncatalysed sigma-bond metathesis
#: and H2-activation reverse barriers reach 3-4 eV, so this is deliberately loose; the certify
#: stage's ranked walk + 3-candidate cap bounds the DFT cost of whatever it admits.
CEILING_MARGIN = 4.5


@dataclass
class Candidate:
    index: int
    x: np.ndarray
    barrier: float                       # eV on the search surface, vs the reactant
    converged: bool
    mode: float = float("nan")           # dominant projected Hessian eigenvalue on the surface
    connects: bool | None = None         # None = not screened (implausible or unresolved)
    unresolved: bool = False             # mode too soft for the screen to be trusted
    sides: list[dict] = field(default_factory=list)
    note: str = ""
    direction: ModeDirection | None = None   # what the dominant mode moves; reported, not screened on


def _side_class(rx, x, formed_factor=FORMED_FACTOR, intact_factor=INTACT_FACTOR) -> tuple[bool, bool]:
    """Classify a relaxed landing as product-like / reactant-like using covalent-radius ratios.

    Ratios rather than the per-reaction absolute thresholds the study scripts used, so a new
    reaction with different elements needs no new numbers. The criterion is otherwise the same one
    the DFT champion verifications used.
    """
    made = all(distances(x, [p])[0] < formed_factor * rx.bond_scale(p) for p in rx.forming)
    intact = all(distances(x, [p])[0] < intact_factor * rx.bond_scale(p) for p in rx.breaking)
    return made, intact


def screen_connectivity(pes, rx, x, *, step: float = 0.30, fmax: float = 0.002,
                        max_iter: int = 2000, h: float = 0.02,
                        min_mode: float = MIN_RESOLVABLE_MODE, log=print):
    """Displace +-`step` A along the dominant mode, relax freely, and read the mapped bonds.

    Relaxed landings, not raw displacements: a hard distance threshold applied to a geometry still
    sitting on a slope once rejected a genuine transition state by 0.01 A. Relaxation is free on a
    learned surface, so it is done properly here (fmax 0.002, not the 0.01 the DFT stage could
    afford).

    Returns (mode, connects, sides, unresolved, direction). The last says which way the dominant
    mode moves the mapped bonds; it is recorded and does not enter the screen's verdict.
    """
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import _projected_modes
    from atomistic_foundation.saddle.verify import _fd_hessian

    lam, V, Q = _projected_modes(_fd_hessian(pes, x, h), x)
    v = Q @ V[:, 0]
    v /= np.linalg.norm(v)
    mode = float(lam[0])
    direction = describe_mode(rx, x, v, mode)
    log(f"    {direction.text()}")
    if abs(mode) < min_mode:
        log(f"    dominant mode {mode:+.4f} is below the resolvability floor {min_mode} — "
            f"UNRESOLVED, deferring connectivity to DFT")
        return mode, None, [], True, direction

    scale = step / float(np.max(np.linalg.norm(v.reshape(-1, 3), axis=1)))
    sides = []
    for sign, tag in ((+1.0, "fwd"), (-1.0, "rev")):
        res = fire_minimize(pes, x + sign * scale * v, fmax_tol=fmax, max_iter=max_iter)
        made, intact = _side_class(rx, res.x)
        sides.append(dict(direction=tag, made=bool(made), intact=bool(intact),
                          converged=bool(res.converged), iterations=int(res.iterations),
                          fingerprint=fingerprint(res.x, rx.fingerprint_pairs)))
        log(f"    {tag}: {sides[-1]['fingerprint']} made={made} intact={intact}"
            f"{'' if res.converged else '  (relaxation NOT converged)'}")
    connects = any(s["made"] for s in sides) and any(s["intact"] for s in sides)
    return mode, connects, sides, False, direction


def run_ensemble(pes, rx, samples, x_react, x_prod=None, *, refine_fmax: float = 0.01,
                 refine_steps: int = 60, min_mode: float = MIN_RESOLVABLE_MODE,
                 max_barrier: float | None = None,
                 checkpoint=None, log=print) -> list[Candidate]:
    """Refine every sample on `pes`, screen the survivors, and return them ranked.

    Ranking is by surface energy and is **advisory**: measured ranking error on the best surface
    (0.031-0.049 eV) sits right at the conformer gaps that decide a champion (0.04-0.2 eV). The
    caller decides how many to certify; see `tsfind.certify.select_for_certification`.
    """
    from atomistic_foundation.saddle.refine import refine_saddle

    e_react = pes.energy(np.asarray(x_react, float).reshape(-1))
    min_barrier = -np.inf
    if max_barrier is None:
        max_barrier = MAX_PLAUSIBLE_BARRIER
        if x_prod is not None:
            # Physical bounds from the reaction energy ON THIS SURFACE: no TS below the product
            # asymptote, and the ceiling must clear the endothermicity.
            dE = (pes.energy(np.asarray(x_prod, float).reshape(-1)) - e_react) * EV
            max_barrier = max(MAX_PLAUSIBLE_BARRIER, dE + CEILING_MARGIN)
            min_barrier = dE - BARRIER_MARGIN
            log(f"  reaction energy on this surface {dE:+.2f} eV -> plausibility window "
                f"[{min_barrier:.2f}, {max_barrier:.2f}] eV")
    cands: list[Candidate] = []
    for i, frame in enumerate(samples):
        x0 = np.asarray(frame, float).reshape(-1)
        cached = checkpoint.get(f"ens_x_{i}") if checkpoint else None
        if cached is not None:
            x, barrier, conv = cached, float(checkpoint.get(f"ens_bar_{i}")), True
        else:
            res = refine_saddle(pes, x0, fmax_tol=refine_fmax, max_steps=refine_steps,
                                hessian_recompute=5, use_analytic=False)
            x = res.x
            conv = bool(res.converged)
            barrier = float((pes.energy(x) - e_react) * EV) if conv else float("inf")
            if checkpoint:
                checkpoint.put(f"ens_x_{i}", x, f"ens_bar_{i}", barrier)
            log(f"  s{i}: refine {'converged' if conv else 'NOT converged'} in {res.steps} steps, "
                f"barrier {barrier:+.3f} eV" if conv else f"  s{i}: refine did NOT converge")
        cands.append(Candidate(index=i, x=x, barrier=barrier, converged=conv))

    log("  connectivity screen:")
    for c in cands:
        if not c.converged:
            c.note = "refinement did not converge"
            continue
        if c.barrier > max_barrier:
            c.note = f"barrier {c.barrier:+.2f} eV exceeds the {max_barrier:.2f} eV ceiling"
            log(f"  s{c.index}: {c.note} — not screened")
            continue
        if c.barrier < min_barrier:
            c.note = (f"barrier {c.barrier:+.2f} eV sits below the product asymptote "
                      f"({min_barrier + BARRIER_MARGIN:+.2f} eV) — cannot connect this reaction")
            log(f"  s{c.index}: {c.note} — rejected, not deferred")
            continue
        log(f"  s{c.index}:")
        screened = screen_connectivity(pes, rx, c.x, min_mode=min_mode, log=log)
        c.mode, c.connects, c.sides, c.unresolved = screened[:4]
        c.direction = screened[4] if len(screened) > 4 else None    # a swapped-in screen may omit it
        if c.unresolved:
            c.note = "dominant mode below the resolvability floor; connectivity deferred to DFT"
        else:
            log(f"    -> {'CONNECTS' if c.connects else 'REJECTED (connects nothing)'}"
                f"  (mode {c.mode:+.4f})")
    return sorted(cands, key=lambda c: c.barrier)


def survivors(cands: list[Candidate]) -> list[Candidate]:
    """Candidates a DFT run should look at: connecting, or unresolved-and-therefore-undecided."""
    return [c for c in cands if c.converged and (c.connects or c.unresolved)]
