"""Jev A's questions must match the guesses they describe, hide the answer, and rest on what is on record."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rdkit", reason="the questions quote the reaction equation")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import jev_a_questions as J

EV = 27.211386245988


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


def test_reaction_energies_match_the_files():
    def molecules(z, side):
        parts = [float(z[k]) for k in z.files if k.startswith(f"frag_{side}_") and k.endswith("_e")]
        return sum(parts) if parts else float(z[f"endpoint_{side}_e"])

    for name in ("rxn1_acyclic_26", "rxn3_ring6_elim_33"):
        z = np.load(REPO / f"data/endpoints/{name}.npz", allow_pickle=True)
        assert round((float(z["esep_prod"]) - float(z["esep_react"])) * EV, 1) == J.REACTION_ENERGY_EV[name]
    for name in ("rxn5_ring6_sin_84", "rxn6_cage_sin_75", "rxn7_dehydro_54"):
        z = np.load(REPO / f"runs/{name}/checkpoint.npz", allow_pickle=True)
        assert round((molecules(z, "prod") - molecules(z, "react")) * EV, 1) == J.REACTION_ENERGY_EV[name]


def test_what_jev_has_to_beat(questions):
    assert J.pass_marks(questions, J.answers()) == {
        "answered": 27, "always no": 18, "plain rule": 23, "knows the reaction only": 25}
