# tests/test_integration_cpu.py
import json, math, pytest
from gpu_dft_diagnose.systems.ladders import alkane
from gpu_dft_diagnose.runner.backends import get_backend
from gpu_dft_diagnose.runner.driver import run_single_point

REF = json.load(open("tests/data/reference_energies.json"))

@pytest.mark.parametrize("n", [1, 2])
def test_cpu_energy_matches_reference(n):
    backend = get_backend("cpu")
    rec = run_single_point(alkane(n), "pbe", "sto-3g", False, backend, "t0")
    key = f"alkane_n{n}_pbe_sto-3g"
    assert math.isclose(rec.energy, REF[key], abs_tol=1e-4)

def test_record_fields_populated():
    backend = get_backend("cpu")
    rec = run_single_point(alkane(1), "pbe", "sto-3g", False, backend, "t0")
    assert rec.n_bf > 0 and rec.scf_iters > 0
    assert rec.timings.total > 0
    assert rec.engine == "cpu"
    assert math.isclose(rec.timings.total, rec.total_wall, abs_tol=1e-6)
