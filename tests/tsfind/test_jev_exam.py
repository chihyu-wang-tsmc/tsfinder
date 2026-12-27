"""The exam must stay the one its marks were earned in, and the marks must follow from the replies on file."""
from __future__ import annotations

import hashlib
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import jev_exam as E

#: Fingerprints of the papers that Claude Opus 5.6 and Kimi K3 sat. If one has to change, the marks start over.
PAPERS = {"jev_a": "a10cb5ac5152af065b52b2418b207373cb075331abce488135c9664666dab267",
          "jev_b": "a5a6a35bb8d5c37d675689d6af8ba9fd400db13f0ceb8f2e0dca5978a8efddb0"}

#: What docs/results/2026-12-27-jev-exam-claude-opus-5-6-and-kimi-k3.md reports.
MARKS = {"jev_a": """\
| examinee | right of 27 | right of the 20 settled |
| claude-opus-5-6 #1 | 25 | 20 | 9.5 of 10 | rxn4 s3 | rxn3 s1 |
| claude-opus-5-6 #2 | 23 | 18 | 10 of 10 | rxn4 s3 | rxn3 s1, rxn7 s0, rxn7 s1 |
| kimi-k3 #1 | 23 | 17 | 8 of 10 | none | rxn3 s1, rxn7 s0, rxn7 s1, rxn7 s2 |
| kimi-k3 #2 | 22 | 16 | 9.5 of 10 | none | rxn3 s1, rxn3 s3, rxn7 s0, rxn7 s1, rxn7 s2 |
| plain rule | 24 | 18 | 8 of 10 | none | rxn3 s1, rxn7 s0, rxn7 s1 |
| always no | 17 | 15 | 5 of 10 |
| knows the reaction only | 24 | 18 | 5 of 10 | rxn3 s0, rxn3 s4, rxn7 s4 | none |
claude-opus-5-6 #3 sat 10 questions only: 9 right
claude-opus-5-6: same answer every time on 25 of 27; changed on rxn7 s0, rxn7 s1.
kimi-k3: same answer every time on 26 of 27; changed on rxn3 s3.
kimi-k3: 8 probabilities contradicted their own answer and were turned around.""", "jev_b": """\
| examinee | right of 18 | right of the 5 settled |
| claude-opus-5-6 #1 | 17 | 5 | 13 of 15 | 4 | none | rxn3 s1 |
| claude-opus-5-6 #2 | 17 | 5 | 14 of 15 | 4 | none | rxn3 s1 |
| kimi-k3 #1 | 17 | 5 | 15 of 15 | 4 | none | rxn3 s1 |
| kimi-k3 #2 | 16 | 5 | 14 of 15 | 5 | none | rxn3 s1, rxn4 s5 |
| plain rule | 17 | 5 | 14 of 15 | 5 | rxn3 s0 | none |
| always yes | 13 | 3 | 7.5 of 15 | 7 | none | rxn2 s5, rxn3 s1, rxn3 s2, rxn4 s5, rxn7 s2 |
| knows the reaction only | 13 | 3 | 7.5 of 15 | 7 | none | rxn2 s5, rxn3 s1, rxn3 s2, rxn4 s5, rxn7 s2 |
claude-opus-5-6 #1 rxn3: s1 84, s4* 80, s0* 55, s2 2
claude-opus-5-6 #2 rxn3: s4* 83, s1 68, s0* 58, s2 1
kimi-k3 #1 rxn3: s4* 80, s0* 74, s1 65, s2 22
kimi-k3 #2 rxn3: s4* 78, s1 70, s0* 62, s2 8
claude-opus-5-6: same answer every time on 18 of 18.
kimi-k3: same answer every time on 17 of 18; changed on rxn4 s5."""}

#: What it says the marks were while the key still had rxn3 s0 as failing, which is what it said when they sat.
MARKS_BEFORE = {"jev_a": """\
| claude-opus-5-6 #1 | 24 |
| claude-opus-5-6 #2 | 22 |
| kimi-k3 #1 | 22 |
| kimi-k3 #2 | 21 |
| plain rule | 23 |
| always no | 18 |""", "jev_b": """\
| claude-opus-5-6 #1 | 16 | 5 | 13 of 14 | 5 |
| claude-opus-5-6 #2 | 16 | 5 | 14 of 14 | 5 |
| kimi-k3 #1 | 16 | 5 | 14 of 14 | 5 |
| kimi-k3 #2 | 15 | 5 | 14 of 14 | 6 |
| plain rule | 18 | 5 | 14 of 14 | 4 | none | none |
| always yes | 12 | 3 | 7 of 14 | 8 |"""}

#: DFT runs if rxn3's lowest barrier that passes is s0's, and if it is s4's. Both pass; which is lower is not settled.
DFT_RUNS = {"claude-opus-5-6 #1": (4, 5), "claude-opus-5-6 #2": (4, 5), "kimi-k3 #1": (4, 5), "kimi-k3 #2": (5, 6),
            "plain rule": (5, 4), "always yes": (7, 8), "knows the reaction only": (7, 8)}

both = pytest.mark.parametrize("exam", ("jev_a", "jev_b"))


def files(exam: str) -> list[Path]:
    return sorted((E.DATA / exam / "replies").glob("*.jsonl"))


@both
def test_the_papers_are_the_ones_that_were_sat(exam):
    papers = "\n".join(E.paper(exam, q) for q in E.questions(exam))
    assert hashlib.sha256(papers.encode()).hexdigest() == PAPERS[exam]


def test_a_paper_that_names_its_question_is_refused():
    q = E.questions("jev_b")[0]
    for giveaway in (q["id"], q["id"].split("/")[0], q["id"].split("_")[0]):
        with pytest.raises(ValueError, match="names its own question"):
            E.paper("jev_b", {**q, "state": {**q["state"], "note": giveaway}})


@both
def test_replies_are_whole_and_in_the_form_asked_for(exam):
    asked = {q["id"] for q in E.questions(exam)}
    (name, _), = E.questions(exam)[0]["questions"].items()
    assert [path.stem for path in files(exam)] == ["claude-opus-5-6", "kimi-k3"]
    for path in files(exam):
        rows = E.replies(path)
        assert {(r["model"], r["effort"]) for r in rows} == {(path.stem, "max")}
        assert len({(r["id"], r["repeat"]) for r in rows}) == len(rows)
        for repeat in (1, 2):
            assert {r["id"] for r in rows if r["repeat"] == repeat} == asked
        for r in rows:
            assert E.read_reply(name, json.dumps(r)).items() <= r.items()


@both
def test_the_marks_reported_are_the_marks_earned(exam, capsys, monkeypatch):
    on_file = E.answers
    for marks, changed in ((MARKS, {}), (MARKS_BEFORE, {"rxn3_ring6_elim_33/s0": False})):
        monkeypatch.setattr(E, "answers", lambda exam: {**on_file(exam), **changed})
        assert E.mark(Namespace(exam=exam, replies=files(exam))) == 0
        printed = capsys.readouterr().out
        for line in marks[exam].splitlines():
            assert line in printed


def test_the_rule_to_beat_is_the_one_from_jev_a():
    import jev_a_questions as A

    for q in E.questions("jev_a"):
        assert E.plain_rule("jev_a", q["state"]) == A.plain_rule(q["state"])


def test_a_reply_in_another_form_is_refused():
    good = '{"x": true, "probability": 70, "reason": "because"}'
    assert E.read_reply("x", f"```json\n{good}\n```") == json.loads(good)
    for bad in ('{"x": "true", "probability": 70, "reason": ""}', '{"x": true, "probability": 0.7, "reason": ""}',
                '{"x": true, "probability": 170, "reason": ""}'):
        with pytest.raises(ValueError, match="not in the form"):
            E.read_reply("x", bad)


def test_a_probability_on_the_wrong_side_of_its_answer_is_turned_around():
    assert [E.chance("x", {"x": x, "probability": p}) for x, p in
            ((False, 10), (False, 90), (True, 70), (True, 30), (True, 50), (False, 50))] == [10, 10, 70, 70, 50, 50]


def test_dft_runs_stop_at_the_lowest_barrier_that_passes():
    asked = [{"id": f"r/s{i}", "state": {"on_the_learned_surface": {"place_in_line": f"{i + 1} of 4"}}}
             for i in range(4)]
    key = {"r/s0": False, "r/s1": False, "r/s2": True, "r/s3": True}
    assert E.dft_runs(asked, key, dict.fromkeys(key, True)) == 3                    # today's order
    assert E.dft_runs(asked, key, key) == 1
    assert E.dft_runs(asked, key, {**key, "r/s0": True}) == 2
    assert E.dft_runs(asked, key, {**key, "r/s2": False}) == 4                      # the best one refused


def test_the_dft_runs_reported_for_either_order_of_s0_and_s4():
    asked, key, said = E.questions("jev_b"), E.answers("jev_b"), E.plain_answers("jev_b")
    for path in files("jev_b"):
        for r in E.replies(path):
            said.setdefault(f"{r['model']} #{r['repeat']}", {})[r["id"]] = r["passes_dft"]
    until_s4 = {**key, "rxn3_ring6_elim_33/s0": False}                              # s0 no longer ends the search
    assert {who: (E.dft_runs(asked, key, a), E.dft_runs(asked, until_s4, a)) for who, a in said.items()} == DFT_RUNS


def test_nothing_leaves_without_send(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", None)                               # importing it would fail
    args = Namespace(exam="jev_b", replies=tmp_path / "replies.jsonl", only=None, first=1, repeats=2, send=False,
                     model="kimi-k3", url="https://example.invalid", effort="max", at_once=1)
    assert E.ask(args) == 0
    assert "36 calls to make" in (printed := capsys.readouterr().out) and "nothing sent" in printed
    assert not args.replies.exists()
