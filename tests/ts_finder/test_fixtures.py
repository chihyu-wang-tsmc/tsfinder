from ts_finder.io.fixtures import ch4_ch3s, sih4


def test_ch4_ch3s_is_35e_doublet():
    s = ch4_ch3s()
    assert s.n_elec == 35 and s.mult == 2 and s.n_atom == 10


def test_sih4_is_18e_singlet():
    s = sih4()
    assert s.n_elec == 18 and s.mult == 1 and any(a[0] == "Si" for a in s.atoms)
