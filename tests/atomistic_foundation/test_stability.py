import pytest
from pyscf import gto, scf
from atomistic_foundation.mr.active_space import ActiveSpace
from atomistic_foundation.mr.stability import active_space_stability, StabilityReport


@pytest.mark.slow
def test_active_space_stability_reports_swing():
    # Small enough for a slow test: H2 / 6-31g has 4 orbitals -> CAS(2,2) base, +1 -> CAS(2,3).
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    base = ActiveSpace(n_elec=2, n_orb=2, ao_labels=("H 1s",), threshold=0.2, boundary_margin=0.5)
    rep = active_space_stability(mf, base, deltas=(1,), tol=2e-3)
    assert isinstance(rep, StabilityReport)
    assert 2 in rep.energies and 3 in rep.energies       # base and +1 both computed
    assert rep.max_swing >= 0.0
    assert isinstance(rep.stable, bool)
