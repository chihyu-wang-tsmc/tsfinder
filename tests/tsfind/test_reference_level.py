"""The acceptance standard, pinned.

Certificates do not transfer across levels of theory — this project demonstrated that twice (four
B3LYP species failed re-certification at wb97x; two objects failed the other way). So the reference
level is a single constant, everything derives from it, and this test makes changing it a loud,
deliberate act that must arrive together with a full re-certification.
"""
from tsfind.surfaces import INFO, REFERENCE_LEVEL, reference_label


def test_reference_is_the_vendor_confirmed_level():
    assert REFERENCE_LEVEL == dict(functional="wb97x", basis="6-311+g(d,p)", disp="d3bj", df=True)


def test_label_matches_the_level():
    assert reference_label() == "wb97x+d3bj/6-311+g(d,p)"
    assert INFO["dft"].level == reference_label()


def test_no_component_resurrects_the_old_level():
    from ts_finder.method.config import MethodConfig

    cfg = MethodConfig()
    assert cfg.functional == REFERENCE_LEVEL["functional"]
    assert cfg.basis == REFERENCE_LEVEL["basis"]
