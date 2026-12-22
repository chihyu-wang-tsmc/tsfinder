from ts_finder.method.config import RobustnessConfig
from ts_finder.method.robustness import build_ladder, Strategy


def test_ladder_starts_plain_and_escalates():
    l = build_ladder(RobustnessConfig())
    assert [s.name for s in l][0] == "default"
    assert l[0].level_shift == 0.0 and l[0].stability is False
    # later strategies turn on stability / shift / damp
    assert any(s.stability for s in l)
    assert any(s.level_shift > 0 and s.damp > 0 for s in l)


def test_ladder_has_projection_when_enabled():
    l = build_ladder(RobustnessConfig(try_project=True))
    assert any(s.project_from is not None for s in l)


def test_ladder_skips_projection_when_disabled():
    l = build_ladder(RobustnessConfig(try_project=False))
    assert all(s.project_from is None for s in l)


def test_ladder_uses_configured_init_guess():
    l = build_ladder(RobustnessConfig(init_guess="atom"))
    assert l[0].init_guess == "atom"


def test_ladder_ends_with_soscf_rung():
    # final rescue rung: second-order SCF for oscillating/near-degenerate cases (grounded on the
    # SiH4 three-center point). Present regardless of try_project; everything earlier stays plain.
    # try_project defaults to True — the False arm must be explicit or both arms test the same ladder
    for rc in (RobustnessConfig(try_project=False), RobustnessConfig(try_project=True)):
        l = build_ladder(rc)
        assert l[-1].name == "soscf" and l[-1].soscf is True
        assert all(s.soscf is False for s in l[:-1])


def test_strategy_positional_construction_still_works():
    # soscf was appended as a DEFAULTED field: pre-existing positional constructions must not break
    s = Strategy("default", "minao", 0.0, 0.0, False, None)
    assert s.soscf is False
