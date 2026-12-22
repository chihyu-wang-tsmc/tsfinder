"""Which candidates reach the reference stage, and when the walk down the ranking stops.

Reaction 6 is the case that shapes this: its lowest-barrier candidate certifies as a genuine
index-1 saddle and connects nothing, while the true transition state sits 0.14 eV higher — well
outside any sane error band. A selector that takes a fixed slice off the top of the ranking reports
failure with the right answer two rows down.
"""
from __future__ import annotations

import pytest

from tsfind.certify import DEFAULT_ERROR_BAND, select_for_certification


class _Cand:
    def __init__(self, index, barrier):
        self.index = index
        self.barrier = barrier


def test_band_keeps_candidates_the_surface_cannot_separate():
    cands = [_Cand(0, 1.325), _Cand(3, 1.385), _Cand(2, 1.497)]
    picked = select_for_certification(cands, error_band=DEFAULT_ERROR_BAND)
    assert [c.index for c in picked] == [0, 3]      # 0.060 eV apart: not safely separated


def test_band_excludes_a_clearly_separated_runner_up():
    cands = [_Cand(0, 1.000), _Cand(1, 1.400)]
    assert [c.index for c in select_for_certification(cands)] == [0]


def test_default_band_clears_the_measured_ranking_error():
    """The band must exceed the best surface's measured 0.055 eV maximum pairwise ranking error.

    The previous 0.06 default left 0.005 eV of margin, and the one real case it decided came out at
    0.0600000000000001 against it — a floating-point coin flip choosing which conformer ships.
    """
    assert DEFAULT_ERROR_BAND > 0.055


def test_non_finite_barriers_are_dropped():
    cands = [_Cand(0, float("inf")), _Cand(1, 1.0)]
    assert [c.index for c in select_for_certification(cands)] == [1]


def test_empty_input_is_not_an_error():
    assert select_for_certification([]) == []


def test_max_n_caps_the_spend():
    cands = [_Cand(i, 1.0 + 0.01 * i) for i in range(6)]
    assert len(select_for_certification(cands, max_n=2)) == 2


def test_plausibility_window_scales_with_endothermicity():
    """A fixed 3 eV ceiling discards every candidate of a +2.4 eV endothermic reaction, and a
    sub-asymptote saddle can never connect it. Both bounds must come from the reaction energy."""
    from tsfind.ensemble import BARRIER_MARGIN, CEILING_MARGIN, MAX_PLAUSIBLE_BARRIER

    dE = 2.36
    ceiling = max(MAX_PLAUSIBLE_BARRIER, dE + CEILING_MARGIN)
    floor = dE - BARRIER_MARGIN
    assert ceiling > 6.5          # a 6.5 eV candidate (reverse ~3.8) must survive the junk guard
    assert floor > 0.5            # a +0.2 eV soft saddle must be rejected outright
