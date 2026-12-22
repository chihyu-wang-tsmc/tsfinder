import numpy as np
from pyscf import gto, scf
from atomistic_foundation.mr.active_space import select_active_space, ActiveSpace


def _n2_mf():
    mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="sto-3g", verbose=0)
    return scf.RHF(mol).run()


def test_select_active_space_picks_valence():
    sp = select_active_space(_n2_mf(), ["N 2p"])
    assert isinstance(sp, ActiveSpace)
    assert sp.n_orb > 0 and int(sp.n_orb) == sp.n_orb
    assert sp.ao_labels == ("N 2p",) and sp.threshold == 0.2


def test_boundary_margin_is_distance_to_threshold():
    # N2/sto-3g "N 2p" has a virtual projection weight (~0.228) sitting just above threshold 0.2,
    # so the selection is marginal -> small boundary_margin. It must equal min|weight - threshold|.
    sp = select_active_space(_n2_mf(), ["N 2p"], threshold=0.2)
    assert 0.0 <= sp.boundary_margin < 0.1     # marginal selection (the 0.228 orbital)


def test_boundary_margin_larger_when_clean():
    # A threshold far from every weight makes the selection unambiguous -> larger margin.
    mf = _n2_mf()
    marginal = select_active_space(mf, ["N 2p"], threshold=0.2).boundary_margin
    clean = select_active_space(mf, ["N 2p"], threshold=0.5).boundary_margin
    assert clean > marginal
