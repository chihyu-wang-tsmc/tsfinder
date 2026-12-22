from gpu_dft_diagnose.runner.config import RunConfig, load_config, expand_matrix

def test_load_default(tmp_path):
    cfg = load_config("configs/default.yaml")
    assert "alkane" in cfg.ladders
    assert "pbe" in cfg.functionals
    assert cfg.thresholds["b_exponent"] >= 2.0

def test_expand_matrix_df_only_for_hybrid():
    cfg = RunConfig(
        ladders={"alkane": [1, 2]}, functionals=["pbe", "b3lyp"],
        bases=["def2-svp"], df_options=[False, True], engine="cpu",
        basis_spot_check=None, thresholds={"b_exponent": 2.7},
    )
    jobs = expand_matrix(cfg)
    pbe = [j for j in jobs if j["functional"] == "pbe"]
    b3 = [j for j in jobs if j["functional"] == "b3lyp"]
    assert all(j["df_on"] is False for j in pbe)       # GGA never DF-varied
    assert {j["df_on"] for j in b3} == {False, True}   # hybrid gets both

def test_expand_matrix_spot_check_limits_basis():
    cfg = RunConfig(
        ladders={"alkane": [1, 2, 3]}, functionals=["pbe"],
        bases=["def2-svp", "def2-tzvp"], df_options=[False], engine="cpu",
        basis_spot_check={"def2-tzvp": [1]}, thresholds={"b_exponent": 2.7},
    )
    jobs = expand_matrix(cfg)
    tzvp = [j for j in jobs if j["basis"] == "def2-tzvp"]
    assert {j["size"] for j in tzvp} == {1}            # only spot-check size
