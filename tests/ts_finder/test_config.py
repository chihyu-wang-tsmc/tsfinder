from ts_finder.method.config import MethodConfig, RobustnessConfig, basis_covers_si

def test_ri_on_by_default():
    assert MethodConfig().df is True

def test_uks_auto_none_by_default():
    assert MethodConfig().uks is None

def test_robustness_defaults():
    rc = RobustnessConfig()
    assert rc.max_cycle >= 100 and rc.init_guess == "sap"

def test_basis_covers_si():
    assert basis_covers_si("def2-tzvp") and basis_covers_si("def2-SVP")
    assert basis_covers_si("sto-3g")            # minimal covers Si too
    assert not basis_covers_si("cc-pVDZ-only-first-row-placeholder")


def test_disp_defaults_none_and_roundtrips():
    # disp must default OFF (no silent level change for existing callers) and carry a value
    assert MethodConfig().disp is None
    assert MethodConfig(disp="d3bj").disp == "d3bj"
