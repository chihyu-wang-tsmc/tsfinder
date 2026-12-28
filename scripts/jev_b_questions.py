"""Turn the candidates waiting for DFT into questions for Jev B, the decision model planned between stages 4 and 5.

A question holds the clues Jev A gets, measured on the structure after the learned surface refined it, and what
that surface says about it: its barrier, its place in line, how sharply it curves down, where its two sides lead.
Nothing DFT computed ON the candidate may enter a question: that is what the answer is made of.

    python scripts/jev_b_questions.py        # rewrite data/jev_b/questions.jsonl, print the counts

The answers are kept by hand in data/jev_b/answers.csv, each with the file and the words it rests on.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import jev_a_questions as A

from tsfind import reactions as R
from tsfind.geometry import read_xyz_frames

OUT = A.REPO / "data" / "jev_b"

#: Reactions with at least one candidate that DFT has judged.
REACTIONS = ("rxn2_ring4_open_27", "rxn3_ring6_elim_33", "rxn4_ring6_open_33", "rxn7_dehydro_54")

QUESTION = {
    "passes_dft": {
        "type": "noul",
        "instructions": "This structure is waiting for DFT. Will DFT certify it as a transition state of the "
                        "reaction?",
        "criteria": {
            "true": "It does: refined with DFT, the structure has exactly one imaginary frequency, with these "
                    "reactants on one side and these products on the other.",
            "false": "It does not: the refinement fails, or it ends at a structure that has another number "
                     "of imaginary frequencies or does not connect these reactants to these products.",
        },
    }
}


def folder(name: str) -> Path:
    """Where `tsfind search` left its records: rxn1-4 were run elsewhere and copied into data/jev_b/runs."""
    copied = OUT / "runs" / name
    return copied if copied.exists() else A.REPO / "runs" / name


def in_line(name: str) -> list[dict]:
    """The candidates the learned surface left for DFT, lowest barrier first."""
    stages = json.loads((folder(name) / "result.json").read_text(encoding="utf-8"))["stages"]
    ranking = [stage["detail"]["ranking"] for stage in stages if stage["name"] == "ensemble"][-1]
    return [c for c in ranking if c["connects"] or c["unresolved"]]


def build() -> list[dict]:
    """One question per candidate in line, in the shape Jev takes: `state` and `questions`."""
    out = []
    for name in REACTIONS:
        rx, line = R.load(name), in_line(name)
        normal, close = A.endpoint_facts(rx)
        for place, c in enumerate(line, 1):
            x, = read_xyz_frames(folder(name) / f"candidate_s{c['index']}.xyz")
            state = {"reaction": A.equation(rx),
                     "products_minus_reactants_eV": A.reaction_energy(rx), **A.clues(rx, x, normal, close),
                     "on_the_learned_surface": {
                         "barrier_eV": round(c["barrier"], 2),
                         "place_in_line": f"{place} of {len(line)}",
                         "downward_curvature_Ha_per_A2": -c["mode"],
                         "two_sides_lead_to": "reactants and products" if c["connects"] else "not known"}}
            out.append({"id": f"{name}/s{c['index']}", "state": state, "questions": QUESTION})
    return out


def answers() -> dict[str, dict]:
    with open(OUT / "answers.csv", encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def main() -> int:
    questions, key = build(), answers()
    with open(OUT / "questions.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)
    print(f"{len(questions)} questions -> {(OUT / 'questions.jsonl').relative_to(A.REPO)}")
    for label, value in (("passes", "1"), ("does not pass", "0"), ("no answer yet", "")):
        print(f"  {label}: {sum(row['answer'] == value for row in key.values())}")
    print("what a model has to beat: python scripts/jev_exam.py mark jev_b")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
