import math
from gpu_dft_diagnose.analyze.classifier import (
    stage_fractions, classify, kernel_worthiness, estimate_throughput,
)

def test_stage_fractions_sum_to_one():
    row = {"total_wall": "10.0", "jk": "6.0", "diag": "2.0",
           "xc": "1.0", "df": "0.5", "other": "0.5"}
    fr = stage_fractions(row)
    assert math.isclose(sum(fr.values()), 1.0, abs_tol=1e-9)
    assert all(v >= 0 for v in fr.values())
    assert math.isclose(fr["jk"], 0.6, abs_tol=1e-9)

def test_classify_disease_B_on_steep_exponent():
    fr = {"jk": 0.5, "diag": 0.3, "xc": 0.1, "df": 0.05, "other": 0.05}
    d = classify(2.9, fr, {"b_exponent": 2.7})
    assert d.disease == "B"
    assert "scaling" in d.recommendation.lower()

def test_classify_disease_A_on_modest_exponent():
    fr = {"jk": 0.7, "diag": 0.15, "xc": 0.05, "df": 0.05, "other": 0.05}
    d = classify(2.1, fr, {"b_exponent": 2.7})
    assert d.disease == "A"
    assert d.dominant_stage == "jk"
    assert d.ceiling > 1.0

def test_kernel_worthiness_flags_library_stage():
    msg = kernel_worthiness("jk", 0.7)
    assert "not worth" in msg.lower()          # jk is library-covered

def test_kernel_worthiness_xc_low_ceiling():
    msg = kernel_worthiness("xc", 0.12)
    assert "1.1" in msg or "1.14" in msg       # ceiling ~1.14 shown

def test_kernel_worthiness_xc_high_ceiling():
    msg = kernel_worthiness("xc", 0.7)
    assert "3.33" in msg                       # ceiling 1/(1-0.7) = 3.33x
    assert "ceiling is low" not in msg

def test_estimate_throughput_recommends_multi_gpu():
    est = estimate_throughput(single_point_seconds=60.0, target_count=10000, n_gpus=8)
    assert est["serial_hours"] > est["wall_hours_n_gpus"]
    assert est["recommend_multi_gpu"] is True
