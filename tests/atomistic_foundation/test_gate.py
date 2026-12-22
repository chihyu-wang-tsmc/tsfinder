import numpy as np, pytest
from atomistic_foundation.gate.detector import (
    assess, GateVerdict, DEFAULT_THRESHOLDS, ideal_s_squared)


class _Scf:                       # assess only reads these two fields
    def __init__(self, s_squared, homo_lumo_gap):
        self.s_squared = s_squared
        self.homo_lumo_gap = homo_lumo_gap


def _benign():
    return _Scf(0.0, 0.4), np.zeros((2, 3))                 # big gap (Ha), no FOD/dev


def _correlated():
    l3 = np.zeros((2, 3)); l3[:, 0] = 0.6                   # large FOD
    return _Scf(0.0, 0.02), l3                              # + tiny gap


def test_benign_not_flagged():
    v = assess(*_benign())
    assert isinstance(v, GateVerdict) and v.mr_recommended is False
    assert set(v.signals) == {"s2_contamination", "homo_lumo_gap", "max_fod", "max_no_occ_dev"}


def test_ideal_s_squared_values():
    assert ideal_s_squared(1) == 0.0        # singlet
    assert ideal_s_squared(2) == 0.75       # doublet, S=1/2 -> 0.5*1.5
    assert ideal_s_squared(3) == 2.0        # triplet, S=1 -> 1*2


def test_clean_radical_s2_does_not_fire():
    # A clean doublet radical has ⟨S²⟩ ≈ 0.75 = S(S+1). With the ideal subtracted, the s2
    # CONTAMINATION is ~0, so the spin signal must NOT fire (it did on raw ⟨S²⟩ before this fix).
    scf = _Scf(s_squared=0.752, homo_lumo_gap=0.4)          # big gap, clean radical
    v = assess(scf, np.zeros((2, 3)), ideal_s2=ideal_s_squared(2))
    assert v.signals["s2_contamination"] < 0.1
    assert "s2_contamination" not in v.reason               # spin symptom did not fire


def test_spin_contaminated_fires():
    # Genuine spin contamination: ⟨S²⟩ well above the ideal -> contamination fires.
    scf = _Scf(s_squared=1.5, homo_lumo_gap=0.4)            # big gap so only s2 can fire
    v = assess(scf, np.zeros((2, 3)), ideal_s2=ideal_s_squared(2))
    assert v.signals["s2_contamination"] == pytest.approx(0.75)
    assert v.mr_recommended is True and "s2_contamination" in v.reason


def test_correlated_flagged():
    v = assess(*_correlated())
    assert v.mr_recommended is True and v.reason


def test_single_proxy_flip_flips_verdict():
    scf, l3 = _benign()
    v_gap = assess(_Scf(0.0, 0.01), l3)                     # only gap tiny
    l3b = l3.copy(); l3b[:, 0] = 0.6
    v_fod = assess(scf, l3b)                                # only FOD large
    assert v_gap.mr_recommended and v_fod.mr_recommended


def test_signals_are_exposed_numbers():
    v = assess(*_correlated())
    assert all(isinstance(x, float) for x in v.signals.values())
