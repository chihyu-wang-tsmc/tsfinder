"""Jev B's questions must match the records they come from, hide the answer, and rest on what is on record."""
from __future__ import annotations

import csv
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rdkit", reason="the questions quote the reaction equation")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import jev_a_checks as C
import jev_a_questions as A
import jev_b_questions as B

from tsfind import reactions as R
from tsfind.ensemble import _side_class
from tsfind.geometry import EV, distances, perm_rmsd, read_xyz_frames

from .test_jev_a_questions import same_equation


@pytest.fixture(scope="module")
def questions():
    return B.build()


def nearest(x, frames, name: str) -> int:
    return int(np.argmin([perm_rmsd(f, x, R.load(name).symbols)[0] for f in frames]))


def candidate(name: str, number: int):
    x, = read_xyz_frames(B.folder(name) / f"candidate_s{number}.xyz")
    return x


def test_the_file_is_what_the_script_builds(questions):
    on_file = [json.loads(line) for line in (B.OUT / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(on_file) == len(questions) == 19
    for stored, built in zip(on_file, questions):
        assert same_equation(stored["state"].pop("reaction"), built["state"]["reaction"])
        assert stored == {**built, "state": {k: v for k, v in built["state"].items() if k != "reaction"}}


def test_a_question_holds_only_what_is_known_before_dft(questions):
    of_jev_a = set(A.build()[0]["state"])
    for q in questions:
        assert set(q["state"]) == of_jev_a | {"on_the_learned_surface"}
        assert set(q["state"]["on_the_learned_surface"]) == {"barrier_eV", "place_in_line",
                                                             "downward_curvature_Ha_per_A2", "two_sides_lead_to"}
        assert q["id"].split("/")[0] not in json.dumps([q["state"], q["questions"]])


def test_answers_follow_the_rule_and_quote_their_source(questions):
    key = B.answers()
    assert list(key) == [q["id"] for q in questions]
    for q in questions:
        row, surface = key[q["id"]], q["state"]["on_the_learned_surface"]
        if not row["answer"]:
            assert not row["source"] and not row["sides_by"], q["id"]
            continue
        assert row["quote"] and row["quote"] in (REPO / row["source"]).read_text(encoding="utf-8"), q["id"]
        assert row["dft_level"] in ("present", "former"), q["id"]
        if row["answer"] == "1":                            # nothing passes before its two sides were looked at
            assert row["sides_by"] in ("dft", "model"), q["id"]
        if row["sides_by"] == "model":
            assert (row["answer"], surface["two_sides_lead_to"]) == ("1", "reactants and products"), q["id"]


def test_log_result_file_and_structures_tell_the_same_story():
    for name in ("rxn1_acyclic_26", *B.REACTIONS):
        line = B.in_line(name)
        log = (B.folder(name) / "run.log").read_text(encoding="utf-8").split("connectivity screen:")[-1]
        assert f"[search] {len(line)} candidate(s) ready for certification" in log, name
        for c in line:
            comment = (B.folder(name) / f"candidate_s{c['index']}.xyz").read_text(encoding="utf-8").splitlines()[1]
            assert comment == f"surface barrier {c['barrier']:+.3f} eV", (name, c["index"])
            verdict = re.split(r"\n  s\d:", log.split(f"\n  s{c['index']}:")[1])[0]
            assert re.search(r"mode (-[\d.]+)", verdict)[1] == f"{c['mode']:.4f}", (name, c["index"])
            assert ("-> CONNECTS" in verdict, "UNRESOLVED" in verdict) == (bool(c["connects"]), c["unresolved"])


def test_answers_belong_to_the_right_candidate():
    """The numbers mean the same thing in the guesses, in these records and in the DFT reports."""
    for name in B.REACTIONS:
        guesses = read_xyz_frames(REPO / f"data/ts_samples/{name}.xyz")
        for c in B.in_line(name):
            if c["index"] < len(guesses):                   # the one after the guesses is the drive's own
                assert nearest(candidate(name, c["index"]), guesses, name) == c["index"], (name, c["index"])
    certified = [(C.OLD_NUMBERS[C.short(path.name)], path)
                 for path in sorted(REPO.glob("deliverable/vendor-level-wb97x/*_ts_s*.xyz"))]
    certified += [(path.parent.name, path) for path in sorted(REPO.glob("runs/*/certified_s*.xyz"))]
    checked = 0
    for name, path in certified:
        if name in B.REACTIONS:
            numbers = [c["index"] for c in B.in_line(name)]
            found = nearest(read_xyz_frames(path)[0], [candidate(name, k) for k in numbers], name)
            assert path.stem.endswith(f"_s{numbers[found]}"), path.name
            checked += 1
    assert checked == 5


def test_rxn3_s0_leads_to_the_reactants_and_to_the_products():
    """Its answer says the opposite of the report of 2026-08-31, so it is checked on the coordinates of both landings:
    every bond is that of one relaxed end. The report's landings are where the same descent was after 20 steps or
    fewer, and "reactant side", its verdict on both, says little: the transition state s4 is on that side as well."""
    rx = R.load("rxn3_ring6_elim_33")
    run = json.loads((B.folder(rx.name) / "s0_certify.json").read_text(encoding="utf-8"))
    ends = np.load(REPO / "data/endpoints/rxn3_ring6_elim_33.npz", allow_pickle=True)
    pairs = list(itertools.combinations(range(1, rx.n_atoms + 1), 2))

    def bonds(x):
        return {p for p, d in zip(pairs, distances(x, pairs)) if d < 1.25 * rx.bond_scale(p)}

    numbers = [c["index"] for c in B.in_line(rx.name)]
    found = nearest(np.reshape(run["ts"]["x"], (-1, 3)), [candidate(rx.name, k) for k in numbers], rx.name)
    assert numbers[found] == 0 and run["ts"]["n_negative"] == 1
    assert bonds(run["sides"]["fwd"]["x"]) == bonds(ends["x_react"]) != bonds(ends["x_prod"])
    assert bonds(run["sides"]["rev"]["x"]) == bonds(ends["x_prod"])

    report = (REPO / "docs/results/2026-08-31-recertification-at-vendor-level.md").read_text(encoding="utf-8")
    for side, landing in (("fwd", [0.967, 2.224, 1.977, 2.293]), ("rev", [0.993, 2.547, 1.815, 1.953])):
        assert f"s0 {side}: {landing}" in report                                            # rxn 6 then, rxn3 now
        halfway, _ = run["sides"][side]["stops"]
        assert halfway["step"] <= 20 and [*halfway["bonds"].values()] == pytest.approx(landing, abs=0.05)
    assert _side_class(rx, candidate(rx.name, 4)) == (False, True)                          # (products, reactants)


def test_rxn3_s0_has_the_lowest_barrier_that_passes():
    """Below s4 once both, and the reactants, are refined to forces ten times smaller than the program stops at. It is
    also ahead of s4 in line, so the DFT runs that `jev_exam.py mark` counts end at the right one."""
    rx = "rxn3_ring6_elim_33"
    with open(B.folder(rx) / "s0_s4_refined.csv", encoding="utf-8", newline="") as f:
        refined = {row.pop("quantity"): row for row in csv.DictReader(f)}
    energy = {k: float(v) * EV for k, v in refined["energy_Ha"].items()}
    assert all(float(f) < 0.0005 for f in refined["fmax_Ha_A"].values())
    for s, barrier in (("s0", 0.668), ("s4", 1.029)):
        assert refined["n_imag"][s] == "1" and energy[s] - energy["reactant"] == pytest.approx(barrier, abs=5e-4)
        assert (refined["fwd_side"][s], refined["rev_side"][s]) == ("product", "reactant")
    assert energy["s4"] - energy["s0"] == pytest.approx(0.361, abs=5e-4)

    before = json.loads((B.folder(rx) / "s0_certify.json").read_text(encoding="utf-8"))
    old = {"s0": before["ts"]["E_Ha"], "s4": before["E_s4_Ha"], "reactant": before["complex_Ha"]}
    for k, lower in refined["below_old_structure_eV"].items():
        assert old[k] * EV - energy[k] == pytest.approx(float(lower), abs=1e-4)
    line = [c["index"] for c in B.in_line(rx)]
    assert line.index(0) < line.index(4)


def test_rxn1_would_put_the_plain_rule_to_the_test():
    """The learned surface connects all five guesses, though DFT found two and four imaginary frequencies in some."""
    line = B.in_line("rxn1_acyclic_26")
    assert [c["index"] for c in line] == [0, 3, 4, 1, 2] and all(c["connects"] for c in line)
    report = REPO / "docs/results/2026-07-26-rxn4-barrier-correction-and-rits-eval.md"      # rxn4 then, rxn1 now
    assert "RitS samples included index-2 and index-4 saddles" in report.read_text(encoding="utf-8")
