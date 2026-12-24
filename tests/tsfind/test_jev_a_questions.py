"""Jev A's questions must match the guesses they describe, hide the answer, and rest on what is on record."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("rdkit", reason="the questions quote the reaction equation")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import jev_a_checks as C
import jev_a_questions as J

from tsfind import reactions as R


@pytest.fixture(scope="module")
def questions():
    return J.build()


def same_equation(a: str, b: str) -> bool:
    """The same molecules, however this version of RDKit orders their atoms."""
    from rdkit import Chem

    def key(text):
        return [sorted(Chem.MolToSmiles(Chem.MolFromSmiles(f)) for f in side.split(".")) for side in text.split(">>")]

    return key(a) == key(b)


def test_the_file_is_what_the_script_builds(questions):
    on_file = [json.loads(line) for line in (J.OUT / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(on_file) == len(questions) == 35
    for stored, built in zip(on_file, questions):
        assert same_equation(stored["state"].pop("reaction"), built["state"]["reaction"])
        assert stored == {**built, "state": {k: v for k, v in built["state"].items() if k != "reaction"}}


def test_the_short_equation_is_the_same_reaction():
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    def formulas(text):
        return [sorted(CalcMolFormula(Chem.MolFromSmiles(m)) for m in side.split(".")) for side in text.split(">>")]

    for name in R.available():
        rx = R.load(name)
        assert formulas(J.equation(rx)) == formulas(rx.smiles), name


def test_a_question_holds_only_what_is_known_before_stage_2(questions):
    for q in questions:
        assert set(q["state"]) == {"reaction", "products_minus_reactants_eV", "bonds_that_must_change",
                                   "ring_of_the_four_atoms", "bonds_that_must_not_change",
                                   "unbonded_atoms_touching"}
        assert q["id"].split("/")[0] not in json.dumps([q["state"], q["questions"]])


def test_answers_follow_the_rule_and_quote_their_source(questions):
    key = J.answers()
    assert list(key) == [q["id"] for q in questions]
    for name, row in key.items():
        if row["screen"] == "rejected" or row["dft"] == "failed":
            expected = "0"
        else:
            expected = "1" if (row["screen"], row["dft"]) == ("kept", "passed") else ""
        assert row["answer"] == expected, name
        for stage in ("screen", "dft"):
            if row[stage]:
                source = (REPO / row[f"{stage}_source"]).read_text(encoding="utf-8")
                assert row[f"{stage}_quote"] and row[f"{stage}_quote"] in source, (name, stage)


def test_reaction_energies_match_the_reports():
    def reported(file, number):
        assert number in (REPO / "docs/results" / file).read_text(encoding="utf-8")
        return round(float(number.replace("−", "-")), 1)

    energy = {name: J.reaction_energy(R.load(name)) for name in R.available()}
    batch_1 = "2026-07-23-rxn6-and-stepwise-mechanism-synthesis.md"
    assert energy["rxn1_acyclic_26"] == reported(batch_1, "−1.36")
    assert energy["rxn2_ring4_open_27"] == reported(batch_1, "−2.54")
    assert energy["rxn3_ring6_elim_33"] == reported(batch_1, "−0.39")
    assert energy["rxn7_dehydro_54"] == reported("2026-09-07-rxn7-dehydro-first-batch2-certification.md", "+2.36")
    assert energy["rxn4_ring6_open_33"] == -1.5         # in no report: jev_a_checks.py --energy
    assert (energy["rxn5_ring6_sin_84"], energy["rxn6_cage_sin_75"]) == (-0.9, -1.4)


def test_what_jev_has_to_beat(questions):
    assert J.pass_marks(questions, J.answers()) == {
        "answered": 27, "always no": 18, "plain rule": 23, "knows the reaction only": 25}


def test_answers_belong_to_the_right_guess():
    matched = C.numbering()
    assert len(matched) == 14 and all(number == nearest for _, number, nearest in matched)


def test_other_code_measures_the_same(questions):
    count, apart = C.largest_disagreement(questions, C.measured_again())
    assert count == 6 * len(questions) and apart < 0.0051


def test_what_the_limits_rest_on(questions):
    key, again = J.answers(), C.measured_again()
    every, ring, final = C.squeezed()
    assert (len(every), len(ring), len(final)) == (8, 7, 4)
    assert "rxn4_ring6_open_33/s1" in every and key["rxn4_ring6_open_33/s1"]["answer"] == "1"
    assert all(key[guess]["answer"] == "0" for guess in final)
    table = C.limits(questions, key)
    assert [table[2.4, s] for s in C.STRETCHED] == [(14, 2), (14, 1), (14, 0), (14, 0), (14, 0), (13, 0), (11, 0),
                                                    (10, 0)]
    assert C.project_limits(again, key) == (10, 0)
    assert len(C.suspicious(again)) == 13
    assert C.ordinary_change(again)[0] < 1.04
