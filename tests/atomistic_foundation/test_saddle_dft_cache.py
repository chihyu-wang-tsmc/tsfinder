import numpy as np
import pytest
import atomistic_foundation.saddle.dft_pes as dft_pes
from atomistic_foundation.saddle.dft_pes import CachedDFTPES, DFTPES


def test_cache_shares_one_solve_and_reuses(monkeypatch):
    # fast: no DFT — a counting stub for energy_and_gradient proves the cache's solve accounting
    calls = {"n": 0}

    def fake_eag(species, cfg, backend):
        calls["n"] += 1
        n = species.n_atom
        return -float(calls["n"]), np.full((n, 3), float(calls["n"]))   # distinct per solve

    monkeypatch.setattr(dft_pes, "energy_and_gradient", fake_eag)
    pes = CachedDFTPES(("O", "H", "H"), cfg=None, backend=None, mult=1)
    x1 = np.zeros(9)
    x2 = np.ones(9)

    e1 = pes.energy(x1)
    g1 = pes.gradient(x1)              # same geometry -> served from the SAME solve
    assert pes.scf_solves == 1
    assert e1 == -1.0
    assert np.allclose(g1, np.full(9, 1.0) / dft_pes._ANGSTROM_PER_BOHR)

    pes.energy(x2)                     # new geometry -> a second solve
    assert pes.scf_solves == 2

    pes.gradient(x1)                   # cache hit -> no new solve
    assert pes.scf_solves == 2


@pytest.mark.slow
def test_cached_matches_uncached_on_real_dft():
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    cfg = MethodConfig(functional="pbe", basis="sto-3g", df=True)
    x = np.array([0.0, 0.0, 0.0, 0.62, 0.62, 0.0, -0.62, 0.62, 0.0])
    cached = CachedDFTPES(("O", "H", "H"), cfg, get_backend("cpu"), mult=1)
    plain = DFTPES(("O", "H", "H"), cfg, get_backend("cpu"), mult=1)
    assert np.allclose(cached.gradient(x), plain.gradient(x), atol=1e-8)
    assert abs(cached.energy(x) - plain.energy(x)) < 1e-8
