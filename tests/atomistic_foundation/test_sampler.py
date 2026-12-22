from ts_finder.io.species import Species
from atomistic_foundation.pipeline.sampler import sample_geometries

def _h2(): return Species(0, (("H",0.,0.,0.),("H",0.,0.,0.74)), 1)

def test_includes_equilibrium_and_nonequilibrium():
    geoms = sample_geometries(_h2(), n_perturb=3, n_scan=3, seed=0)
    origins = {g.origin for g in geoms}
    assert "equilibrium" in origins
    assert origins & {"bond_scan", "perturbation"}          # non-equilibrium present
    assert len(geoms) >= 1 + 3 + 3

def test_deterministic():
    a = sample_geometries(_h2(), seed=7); b = sample_geometries(_h2(), seed=7)
    assert [g.atoms for g in a] == [g.atoms for g in b]

def test_geometries_are_valid():
    for g in sample_geometries(_h2(), seed=1):
        assert len(g.atoms) == 2 and all(len(a) == 4 for a in g.atoms)
