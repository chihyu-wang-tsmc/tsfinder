import math, pytest
pytest.importorskip("gpu4pyscf")

from ts_finder.io.fixtures import ch4_ch3s
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from ts_finder.method.scf import run_scf

def test_gpu_fixture_converges_uks_ri():
    cfg = MethodConfig(functional="pbe", basis="def2-svp", df=True)
    res = run_scf(ch4_ch3s(), cfg, get_backend("gpu"))
    assert res.engine == "gpu" and res.converged and math.isfinite(res.energy)
    assert 0.6 < res.s_squared < 1.3


def test_gpu_soscf_rung_runs_on_gpu():
    # Grounded surprise: class-level hasattr(dft.RKS, "newton") is False, but the INSTANCE
    # (dynamically-composed DF wrapper) does have newton() and it works -- so the soscf rung is
    # live on GPU too. The hasattr guard in backends_gpu stays as a version safety net: if a
    # future gpu4pyscf drops newton, the rung returns honestly-unconverged instead of crashing.
    from ts_finder.io.species import Species
    from ts_finder.method.robustness import build_ladder
    from ts_finder.method.config import RobustnessConfig
    h2 = Species(0, (("H", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.74)), 1)
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    soscf = build_ladder(RobustnessConfig())[-1]
    assert soscf.soscf is True
    res = get_backend("gpu").attempt_scf(h2, cfg, soscf)
    assert res.strategy == "soscf"
    assert res.converged is True            # newton engaged and solved H2
    assert math.isfinite(res.energy)


_SIH3CL = None


def _sih3cl():
    from ts_finder.io.species import Species
    return Species(0, (("Si", 0.0, 0.0, 0.0), ("H", 0.85, 0.85, 0.85),
                       ("H", -0.85, -0.85, 0.85), ("H", -0.85, 0.85, -0.85),
                       ("Cl", 1.2, -1.2, -1.2)), 1)


def test_gpu_energy_and_gradient_b3lyp_d3():
    # M19: the labeling path works on the GPU backend at the vendor level (b3lyp-d3/def2-tzvp)
    import numpy as np
    from ts_finder.method.gradient import energy_and_gradient
    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    e, g = energy_and_gradient(_sih3cl(), cfg, get_backend("gpu"))
    assert math.isfinite(e)
    g = np.asarray(g)
    assert g.shape == (5, 3) and np.all(np.isfinite(g))
    assert isinstance(g, np.ndarray)                    # CuPy converted at the boundary


def test_gpu_matches_cpu_energy_and_gradient():
    # Correctness, not just "it runs": both backends must produce the SAME physics.
    # Grounded margins: dE 3.6e-11 Ha, max|dG| 1.2e-6 Ha/Bohr -> tolerances 3 orders looser.
    import numpy as np
    from ts_finder.method.gradient import energy_and_gradient
    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    e_c, g_c = energy_and_gradient(_sih3cl(), cfg, get_backend("cpu"))
    e_g, g_g = energy_and_gradient(_sih3cl(), cfg, get_backend("gpu"))
    assert abs(e_c - e_g) < 1e-8
    assert np.abs(np.asarray(g_c) - np.asarray(g_g)).max() < 1e-4


def test_gpu_d3_reaches_the_solver():
    # disp="d3bj" must actually change the energy (grounded contribution -0.0056 Ha on SiH3Cl)
    from ts_finder.method.gradient import energy_and_gradient
    base = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True)
    e0, _ = energy_and_gradient(_sih3cl(), base, get_backend("gpu"))
    e1, _ = energy_and_gradient(_sih3cl(), MethodConfig(functional="b3lyp", basis="def2-tzvp",
                                                        df=True, disp="d3bj"), get_backend("gpu"))
    assert abs(e1 - e0) > 1e-3


def test_gpu_dft_pes_consumer_path():
    # Pins the spec claim "DFTPES/CachedDFTPES work on GPU with no change" with a test instead of
    # inspection: one solve yields energy AND flat Ha/Angstrom gradient through the PES protocol.
    import numpy as np
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    pes = CachedDFTPES(("Si", "H", "H", "H", "Cl"), cfg, get_backend("gpu"))
    x = np.array([0.0, 0.0, 0.0, 0.85, 0.85, 0.85, -0.85, -0.85, 0.85,
                  -0.85, 0.85, -0.85, 1.2, -1.2, -1.2])
    e = pes.energy(x)
    g = pes.gradient(x)
    assert math.isfinite(e)
    assert isinstance(g, np.ndarray) and g.shape == (15,) and np.all(np.isfinite(g))
    assert pes.scf_solves == 1                     # energy+gradient from ONE cached solve
