"""SCF robustness ladder — a pure escalation sequence (no pyscf)."""
from __future__ import annotations
from dataclasses import dataclass
from .config import RobustnessConfig


@dataclass(frozen=True)
class Strategy:
    name: str
    init_guess: str
    level_shift: float
    damp: float
    stability: bool
    project_from: str | None   # M1: NOT yet wired — backends ignore this field; the
    # "project" rung currently only swaps init_guess+shift+damp, it does NOT do a real
    # small-basis->target-basis density projection (design §4 step 4). Wire in M2 before
    # any consumer trusts a "project" escalation to mean a projection actually happened.
    soscf: bool = False        # second-order SCF (mf.newton()) — the rescue for oscillating /
    # near-degenerate cases where DIIS bounces between states. Defaulted so existing
    # positional Strategy(...) constructions keep working.


def build_ladder(rc: RobustnessConfig) -> list[Strategy]:
    g = rc.init_guess
    ladder = [
        Strategy("default", g, 0.0, 0.0, False, None),
        Strategy("stability", g, 0.0, 0.0, True, None),
        Strategy("shift_damp", g, 0.4, 0.3, True, None),
    ]
    if rc.try_project:
        ladder.append(Strategy("project", "minao", 0.2, 0.2, True, "sto-3g"))
    # Final rung: second-order SCF. Grounded on the SiH4 three-center point (avoided-crossing,
    # fractional occupation 1.72): DIIS oscillates through every earlier rung (~300 s wasted),
    # newton converges in ~6 s to a stability-checked (non-aufbau) solution. Appended LAST so
    # cases that converge earlier see zero behavior change.
    ladder.append(Strategy("soscf", g, 0.0, 0.0, False, None, soscf=True))
    return ladder
