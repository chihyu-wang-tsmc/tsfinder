import math
from gpu_dft_diagnose.analyze.scaling import fit_scaling

def test_cubic_recovered():
    xs = [10, 20, 40, 80]
    ys = [3.0 * x ** 3 for x in xs]
    fit = fit_scaling(xs, ys)
    assert math.isclose(fit.exponent, 3.0, abs_tol=0.02)
    assert fit.r2 > 0.999

def test_linear_recovered():
    xs = [10, 20, 40, 80]
    ys = [5.0 * x for x in xs]
    fit = fit_scaling(xs, ys)
    assert math.isclose(fit.exponent, 1.0, abs_tol=0.02)

def test_drops_nonpositive():
    xs = [10, 20, 40]
    ys = [0.0, 8000.0, 64000.0]   # first point unusable (log 0)
    fit = fit_scaling(xs, ys)
    assert math.isclose(fit.exponent, 3.0, abs_tol=0.05)
