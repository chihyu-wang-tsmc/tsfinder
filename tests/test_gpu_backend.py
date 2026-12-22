import pytest
gpu4pyscf = pytest.importorskip("gpu4pyscf")   # skip entire module without GPU stack

from gpu_dft_diagnose.systems.ladders import alkane
from gpu_dft_diagnose.runner.backends import get_backend
from gpu_dft_diagnose.runner.driver import run_single_point

def test_gpu_run_smoke():
    backend = get_backend("gpu")
    rec = run_single_point(alkane(1), "pbe", "def2-svp", False, backend, "t0")
    assert rec.engine == "gpu" and rec.n_bf > 0
    assert rec.gpu_model != "none"
