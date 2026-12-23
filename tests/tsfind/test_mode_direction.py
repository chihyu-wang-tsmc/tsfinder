"""Which way a negative mode moves — and that saying so never changes a verdict.

Two real cases shape this. The dehydrocoupling's first DFT landing was an index-2 saddle whose
second mode was only a rotating NEt group, and seeing that took a person reading an eigenvector.
Reaction 6 carried an extra negative mode with 71 % of its motion on the reacting atoms that was
only the half-formed HCl turning in place, so "how much of the motion is on the reacting atoms"
cannot be the criterion.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("rdkit", reason="reaction fixtures need RDKit")

from tsfind import reactions as R  # noqa: E402
from tsfind.certify import classify  # noqa: E402
from tsfind.cli import main  # noqa: E402
from tsfind.geometry import distances, read_xyz, write_xyz  # noqa: E402
from tsfind.modes import MIN_ALIGNMENT, describe_mode  # noqa: E402

CHAMPIONS = {                             # filenames keep the old numbering; atom counts settle it
    "rxn1_acyclic_26": "deliverable/vendor-level-wb97x/rxn4_ts_s0.xyz",
    "rxn2_ring4_open_27": "deliverable/vendor-level-wb97x/rxn5_ts_s2.xyz",
    "rxn3_ring6_elim_33": "deliverable/vendor-level-wb97x/rxn6_ts_s4.xyz",
    "rxn4_ring6_open_33": "deliverable/vendor-level-wb97x/rxn7_ts_s0.xyz",
    "rxn7_dehydro_54": "docs/results/data/rxn7_dehydro_54_ts_certified.npz",
}
ETHYL_CH3 = (13, 5, (42, 43, 44))         # rxn7's C13 methyl: carbon, the atom it hangs on, its H


def _champion(name):
    rx, path = R.load(name), R.REPO_ROOT / CHAMPIONS[name]
    if path.suffix == ".npz":
        return rx, np.asarray(np.load(path, allow_pickle=True)["x"], float).reshape(-1)
    symbols, x = read_xyz(path)
    assert symbols == rx.symbols
    return rx, x


def _exchange(rx, x, h=1e-5):
    """Breaking bonds longer, forming bonds shorter: differentiated from the bond lengths alone."""
    def xi(y):
        return sum(distances(y, rx.breaking)) - sum(distances(y, rx.forming))
    return np.array([(xi(x + h * e) - xi(x - h * e)) / (2 * h) for e in np.eye(len(x))])


def _turn(x, atoms, axis, centre):
    """The displacement that starts turning `atoms` (1-based) rigidly about an axis."""
    p = x.reshape(-1, 3)
    d = np.zeros_like(p)
    for a in atoms:
        d[a - 1] = np.cross(axis, p[a - 1] - centre)
    return d.reshape(-1)


def _methyl_rotor(x):
    carbon, neighbour, hydrogens = ETHYL_CH3
    p = x.reshape(-1, 3)
    return _turn(x, hydrogens, p[carbon - 1] - p[neighbour - 1], p[carbon - 1])


class _Saddle:
    """A quadratic surface, stationary at `x0`, that curves down along `modes` and up elsewhere."""

    def __init__(self, x0, *modes, curvature=-0.2, stiffness=0.5):
        self.x0 = np.asarray(x0, float)
        self.H = stiffness * np.eye(len(self.x0))
        for v in np.linalg.qr(np.array(modes).T)[0].T:
            self.H += (curvature - stiffness) * np.outer(v, v)

    def energy(self, x):
        d = np.asarray(x, float) - self.x0
        return float(0.5 * d @ self.H @ d)

    def gradient(self, x):
        return self.H @ (np.asarray(x, float) - self.x0)


@pytest.mark.parametrize("name", sorted(CHAMPIONS))
def test_the_bond_exchange_itself_scores_one(name):
    rx, x = _champion(name)
    d = describe_mode(rx, x, _exchange(rx, x), -0.1)
    assert d.alignment == pytest.approx(1.0, abs=1e-6)
    assert d.along_reaction
    assert all(change > 0 for change in d.breaking.values())
    assert all(change < 0 for change in d.forming.values())


def test_an_eigenvector_has_no_sign():
    rx, x = _champion("rxn1_acyclic_26")
    v = _exchange(rx, x)
    assert describe_mode(rx, x, -v, -0.1) == describe_mode(rx, x, v, -0.1)


def test_a_rotating_methyl_is_not_the_reaction():
    rx, x = _champion("rxn7_dehydro_54")
    d = describe_mode(rx, x, _methyl_rotor(x), -0.0019)
    assert d.alignment == pytest.approx(0.0, abs=1e-9) and not d.along_reaction
    assert d.reacting_share == pytest.approx(0.0, abs=1e-9)
    assert set(d.movers[:3]) == {"H42", "H43", "H44"}       # and the warning can name the group


@pytest.mark.parametrize("name, pair", [("rxn7_dehydro_54", (39, 45)),       # the H2 it releases
                                        ("rxn3_ring6_elim_33", (17, 27))])   # the HCl it releases
def test_a_half_formed_product_turning_in_place_is_not_the_reaction(name, pair):
    """ALL of the motion is on the reacting atoms and the bonds still do not exchange.

    This is why the criterion is the alignment and not the share. Checked for every axis, because
    the nearest miss is a see-saw: one breaking bond lengthens while the other shortens.
    """
    rx, x = _champion(name)
    a, b = (x.reshape(-1, 3)[i - 1] for i in pair)
    bond = (b - a) / np.linalg.norm(b - a)
    e1 = np.cross(bond, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(bond, e1)
    for t in np.linspace(0.0, np.pi, 37):
        d = describe_mode(rx, x, _turn(x, pair, np.cos(t) * e1 + np.sin(t) * e2, (a + b) / 2), -0.01)
        assert d.reacting_share == pytest.approx(1.0)
        assert not d.along_reaction


def test_the_threshold_is_the_one_the_survey_supports():
    """The rates quoted in docs/results/2026-12-23-mode-direction-check.md. Moving the constant out
    of roughly 0.24-0.31 breaks one side or the other."""
    a = np.load(R.REPO_ROOT / "docs/results/data/mode_direction_survey.npz")
    ours, published = a["source"] == "own", a["source"] == "Reaction-QM"
    strongest, along = a["rank"] == 0, a["alignment"] >= MIN_ALIGNMENT
    assert along[ours & strongest].all() and not along[ours & ~strongest].any()

    reaction_modes = published & strongest & (a["eigenvalue"] < -1e-3)
    assert reaction_modes.sum() == 372
    assert np.mean(~along[reaction_modes]) < 0.03            # taken for some other motion
    assert np.mean(along[published & ~strongest]) < 0.01     # some other motion taken for it


@pytest.mark.parametrize("name, alignment", [("rxn1_acyclic_26", 0.79), ("rxn3_ring6_elim_33", 0.51)])
def test_two_delivered_transition_states_move_along_their_reaction_on_dft(name, alignment):
    """Real reference-level modes, from the products research/study/p18b_reference_mode.py archived.

    rxn3 is the one that matters: no other certified geometry here scores lower on GFN2-xTB.
    """
    rx, x = _champion(name)
    z = np.load(R.REPO_ROOT / f"docs/results/data/mode_direction_reference_{name}.npz")
    np.testing.assert_allclose(z["x"], x, atol=1e-6)
    A = z["S"] @ z["HS"].T                                   # the Hessian, inside the searched space
    lam, C = np.linalg.eigh((A + A.T) / 2)
    d = describe_mode(rx, x, z["S"].T @ C[:, 0], lam[0])
    assert d.along_reaction and d.alignment == pytest.approx(alignment, abs=0.01)
    assert all(change > 0 for change in d.breaking.values())
    assert all(change < 0 for change in d.forming.values())


def test_a_rotor_saddle_keeps_its_verdict_and_gets_a_warning():
    """Reported, not gated on: stage 5 does not change except by consensus."""
    rx, x = _champion("rxn7_dehydro_54")
    pes, said = _Saddle(x, _methyl_rotor(x)), []
    checked = classify(pes, x, rx, log=said.append)
    plain = classify(pes, x, log=said.append)

    assert checked.n_negative == plain.n_negative == 1
    assert checked.is_transition_state and plain.is_transition_state
    assert np.array_equal(checked.vib, plain.vib)
    assert plain.directions == []                            # nobody said which bonds should move

    assert not checked.directions[0].along_reaction
    assert "NOT along the reaction" in checked.summary()
    assert any("WARNING" in line and "--irc always" in line for line in said)


def test_a_reaction_saddle_raises_no_warning():
    rx, x = _champion("rxn7_dehydro_54")
    said = []
    cert = classify(_Saddle(x, _exchange(rx, x)), x, rx, log=said.append)
    assert cert.is_transition_state and cert.directions[0].along_reaction
    assert not any("WARNING" in line for line in said)


def test_the_extra_mode_of_an_index_two_saddle_is_named():
    """The dehydrocoupling's s4: a real reaction mode plus a rotating group."""
    rx, x = _champion("rxn7_dehydro_54")
    said = []
    pes = _Saddle(x, _exchange(rx, x))
    rotor = _methyl_rotor(x) / np.linalg.norm(_methyl_rotor(x))
    pes.H -= 0.55 * np.outer(rotor, rotor)                   # softer than the reaction mode
    cert = classify(pes, x, rx, log=said.append)
    assert cert.n_negative == 2 and not cert.is_transition_state
    assert [d.along_reaction for d in cert.directions] == [True, False]
    assert any("H42" in line and "H43" in line and "H44" in line for line in said)
    assert any("1 of 2" in line for line in said)


def _certify(tmp_path, monkeypatch, pes, rx, x):
    """Run stage 5 on one unscreened candidate with `pes` standing in for DFT."""
    from tsfind.run import RunDir, stage_certify

    rd = RunDir(tmp_path, rx.name)
    rd.checkpoint.put("candidate_order", np.array([0]), "ens_x_0", x, "endpoint_react_e", -0.05)
    monkeypatch.setattr("tsfind.surfaces.make_surface", lambda *a, **k: pes)
    code = stage_certify(rx.name, out=str(tmp_path), irc_policy="never")
    return code, json.loads((tmp_path / rx.name / "result.json").read_text())


def test_the_run_record_carries_the_direction_and_the_choice_ignores_it(tmp_path, monkeypatch):
    from tsfind.report import render

    rx, x = _champion("rxn7_dehydro_54")
    code, record = _certify(tmp_path, monkeypatch, _Saddle(x, _methyl_rotor(x)), rx, x)
    assert code == 0 and record["result"]["certified"]       # the verdict is still n_negative == 1
    assert record["result"]["direction"]["along_reaction"] is False
    assert record["stages"][-1]["detail"]["certified"][0]["directions"][0]["movers"][0].startswith("H4")
    assert "**NOT along** the reaction" in render(tmp_path / rx.name)


def test_a_record_from_before_the_check_still_renders(tmp_path):
    from tsfind.report import render

    (tmp_path / "result.json").write_text(json.dumps({"stages": [
        {"name": "ensemble", "status": "ok", "seconds": 1.0, "detail": {"ranking": [
            {"index": 0, "barrier": 1.2, "connects": True, "unresolved": False, "mode": -0.2}]}},
        {"name": "certify", "status": "ok", "seconds": 1.0, "detail": {"certified": [
            {"index": "0", "n_negative": 1, "barrier_eV": 1.3, "connects": True, "steps": 1}]}}]}))
    text = render(tmp_path)
    assert "| s0 | +1.200 | yes | -0.2 | — |" in text
    assert "| s0 | 1 | — | +1.300 | True | 1 |" in text


def test_the_screen_reports_the_direction_even_when_it_defers():
    from tsfind.ensemble import run_ensemble

    rx, x = _champion("rxn1_acyclic_26")
    soft = _Saddle(x, _exchange(rx, x), curvature=-0.02)     # below the resolvability floor
    (cand,) = run_ensemble(soft, rx, [x], x, max_barrier=9.0, log=lambda *_: None)
    assert cand.unresolved and cand.connects is None
    assert cand.direction.along_reaction


def test_a_swapped_in_screen_may_still_return_four_values(monkeypatch):
    """`screen_connectivity` is a documented swap point; replacements predate the direction."""
    from tsfind import ensemble as E

    rx, x = _champion("rxn1_acyclic_26")
    monkeypatch.setattr(E, "screen_connectivity", lambda *a, **k: (-0.2, True, [], False))
    (cand,) = E.run_ensemble(_Saddle(x, _exchange(rx, x)), rx, [x], x, max_barrier=9.0,
                             log=lambda *_: None)
    assert cand.connects and cand.direction is None


def test_verify_checks_the_direction_when_told_the_reaction(tmp_path, monkeypatch, capsys):
    rx, x = _champion("rxn1_acyclic_26")
    monkeypatch.setattr("tsfind.surfaces.make_surface", lambda *a, **k: _Saddle(x, _exchange(rx, x)))
    ts = str(R.REPO_ROOT / CHAMPIONS[rx.name])

    assert main(["verify", ts]) == 0
    assert "pass --reaction" in capsys.readouterr().out
    assert main(["verify", ts, "--reaction", rx.name]) == 0
    assert "along the reaction (1.00)" in capsys.readouterr().out

    shuffled = tmp_path / "shuffled.xyz"                     # same molecule, someone else's order
    write_xyz(shuffled, rx.symbols[::-1], x.reshape(-1, 3)[::-1])
    assert main(["verify", str(shuffled), "--reaction", rx.name]) == 1
    assert "map order" in capsys.readouterr().err
