"""Turn the bundled RitS guesses into questions for Jev A, the decision model planned between stages 1 and 2.

Jev reads text, not coordinates. Each guess becomes the few numbers a chemist looks at first: how far the
changing bonds are from normal, the shape of the four atoms, and whether anything else is torn or crushed.
They come from the guess's coordinates, the equation and the two endpoints. Nothing computed ON the guess by
a learned surface or by DFT may enter a question: that is what the answer is made of.

    python scripts/jev_a_questions.py        # rewrite data/jev_a/questions.jsonl, print the counts

The answers are kept by hand in data/jev_a/answers.csv, each with the file and the words it rests on.
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tsfind import reactions as R
from tsfind.geometry import EV, distances, read_xyz_frames

OUT = REPO / "data" / "jev_a"

BROKEN = 1.45       # times the normal length; the connectivity screen's INTACT_FACTOR
TOUCHING = 1.30     # times the summed covalent radii; the connectivity screen's FORMED_FACTOR

#: Products minus reactants (eV) for the two reactions whose endpoint files lack it: rxn2 from the 2026-07-22
#: report, rxn4 from `jev_a_checks.py --energy`. Both at the former B3LYP-D3(BJ)/def2-TZVP.
ENERGY_NOT_ON_FILE_EV = {"rxn2_ring4_open_27": -2.54, "rxn4_ring6_open_33": -1.52}

QUESTION = {
    "worth_refining": {
        "type": "noul",
        "instructions": "A generative model proposed this structure as the transition state of the reaction. "
                        "Is it worth refining further?",
        "criteria": {
            "true": "Refined, it becomes a true transition state of this reaction: exactly one imaginary "
                    "frequency, with these reactants on one side and these products on the other.",
            "false": "It does not: the refinement fails, or it ends at a structure that has another number "
                     "of imaginary frequencies or does not connect these reactants to these products.",
        },
    }
}


def equation(rx) -> str:
    """The mapped SMILES with hydrogens folded in and numbers left only on the atoms whose bonds change."""
    from rdkit import Chem

    moving = {i for pair in rx.changing for i in pair}
    keep_mapped = Chem.RemoveHsParameters()
    keep_mapped.removeMapped = False

    def short(fragment: str) -> str:
        mol = Chem.MolFromSmiles(fragment, sanitize=False)
        Chem.SanitizeMol(mol)
        for atom in mol.GetAtoms():
            if atom.GetAtomMapNum() not in moving:
                atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(Chem.RemoveHs(mol, keep_mapped))

    return ">>".join(".".join(map(short, side.split("."))) for side in rx.smiles.split(">>"))


def kept_bonds(rx) -> list[tuple[int, int]]:
    """Bonds present in the reactants and in the products."""
    left, right = (R._bond_map(side)[0] for side in rx.smiles.split(">>"))
    return sorted(tuple(sorted(b)) for b in left.keys() & right.keys())


def endpoint_file(rx):
    """The two relaxed endpoints: bundled for rxn1-4, written by `tsfind endpoints` for every later reaction."""
    bundle = REPO / f"data/endpoints/{rx.name}.npz"
    return np.load(bundle if bundle.exists() else REPO / f"runs/{rx.name}/checkpoint.npz", allow_pickle=True)


def reaction_energy(rx) -> float:
    """Products minus reactants on DFT, every molecule on its own (eV).

    One decimal, because rxn1-4 are at the former setting and the later ones at the present standard. The two
    sides of one subtraction are always at the same setting: energies of two settings must never be mixed.
    """
    z = endpoint_file(rx)
    if "esep_prod" in z.files:
        side = {s: float(z[f"esep_{s}"]) for s in ("react", "prod")}
    elif "frag_react_0_e" in z.files:           # a side that is one molecule has no separate fragments
        side = {s: sum(float(z[k]) for k in z.files if k.startswith(f"frag_{s}_") and k.endswith("_e"))
                or float(z[f"endpoint_{s}_e"]) for s in ("react", "prod")}
    else:
        return round(ENERGY_NOT_ON_FILE_EV[rx.name], 1)
    return round((side["prod"] - side["react"]) * EV, 1)


def endpoint_molecules(rx) -> dict[str, list[dict[int, np.ndarray]]]:
    """Relaxed coordinates by atom number, one dict per molecule (or per whole side where that is on file)."""
    z = endpoint_file(rx)
    out = {}
    for side, smiles in zip(("react", "prod"), rx.smiles.split(">>")):
        fragments = [sorted(R._bond_map(f)[1]) for f in smiles.split(".")]
        whole = f"x_{side}" if f"x_{side}" in z.files else f"endpoint_{side}"
        parts = ([(range(1, rx.n_atoms + 1), z[whole])] if whole in z.files else
                 [(maps, z[f"frag_{side}_{i}_x"]) for i, maps in enumerate(fragments)])
        out[side] = [dict(zip(maps, np.reshape(x, (-1, 3)))) for maps, x in parts]
    return out


def endpoint_facts(rx) -> tuple[dict[tuple[int, int], float], set[tuple[int, int]]]:
    """Every bond's normal length (A), and the unbonded pairs that sit close in a relaxed molecule anyway."""
    length = {side: {pair: float(np.linalg.norm(mol[pair[0]] - mol[pair[1]]))
                     for mol in molecules for pair in itertools.combinations(sorted(mol), 2)}
              for side, molecules in endpoint_molecules(rx).items()}
    normal = ({b: length["react"][b] for b in (*rx.breaking, *kept_bonds(rx))}
              | {b: length["prod"][b] for b in rx.forming})
    close = {pair for side in length.values() for pair, d in side.items()
             if pair not in normal and d < TOUCHING * rx.bond_scale(pair)}
    return normal, close


def ring_order(rx) -> tuple[int, int, int, int]:
    """The four atoms in the order they sit around the ring the four changing bonds make."""
    (a, b), (c, d) = rx.breaking
    if tuple(sorted((b, c))) not in rx.forming:
        c, d = d, c
    if {tuple(sorted((b, c))), tuple(sorted((d, a)))} != set(rx.forming):
        raise ValueError(f"{rx.name}: the changing bonds do not close a four-membered ring")
    return a, b, c, d


def clues(rx, x, normal, close) -> dict:
    """What one guess looks like, from its coordinates alone."""
    p = np.asarray(x, float).reshape(-1, 3)
    moving = {i for pair in rx.changing for i in pair}

    def label(i: int) -> str:               # numbered like the equation: only the four moving atoms
        return rx.symbols[i - 1] + (str(i) if i in moving else "")

    def bond(pair) -> str:
        return "-".join(map(label, pair))

    def ratio(pair) -> float:
        return round(distances(p, [pair])[0] / normal[pair], 2)

    ring = ring_order(rx)
    angles = {}
    for k, i in enumerate(ring):
        u, v = p[ring[k - 1] - 1] - p[i - 1], p[ring[(k + 1) % 4] - 1] - p[i - 1]
        cosine = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
        angles[label(i)] = round(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
    corners = p[[i - 1 for i in ring]]
    corners = corners - corners.mean(0)
    off_plane = float(np.abs(corners @ np.linalg.svd(corners)[2][2]).max())

    kept = {pair: ratio(pair) for pair in kept_bonds(rx)}
    longest, shortest = max(kept, key=kept.get), min(kept, key=kept.get)
    touching = [pair for pair in itertools.combinations(range(1, rx.n_atoms + 1), 2)
                if pair not in normal and pair not in close and not moving.issuperset(pair)
                and distances(p, [pair])[0] < TOUCHING * rx.bond_scale(pair)]
    return {
        "bonds_that_must_change": [
            {"bond": bond(pair), "change": "breaks" if pair in rx.breaking else "forms",
             "normal_length_A": round(normal[pair], 2), "length_now_A": round(distances(p, [pair])[0], 2),
             "times_normal": ratio(pair)} for pair in rx.changing],
        "ring_of_the_four_atoms": {
            "order": "-".join(map(label, ring)), "angles_deg": angles, "out_of_plane_A": round(off_plane, 2)},
        "bonds_that_must_not_change": {
            "count": len(kept), "broken": sum(v > BROKEN for v in kept.values()),
            "most_stretched": {"bond": bond(longest), "times_normal": kept[longest]},
            "most_squeezed": {"bond": bond(shortest), "times_normal": kept[shortest]}},
        "unbonded_atoms_touching": len(touching),
    }


def build() -> list[dict]:
    """One question per bundled guess, in the shape Jev takes: `state` and `questions`."""
    out = []
    for name in R.available():
        rx = R.load(name)
        normal, close = endpoint_facts(rx)
        for i, x in enumerate(read_xyz_frames(REPO / f"data/ts_samples/{name}.xyz")):
            state = {"reaction": equation(rx),
                     "products_minus_reactants_eV": reaction_energy(rx), **clues(rx, x, normal, close)}
            out.append({"id": f"{name}/s{i}", "state": state, "questions": QUESTION})
    return out


def answers() -> dict[str, dict]:
    with open(OUT / "answers.csv", encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def plain_rule(state) -> bool:
    """The rule Jev A has to beat: worth refining unless a changing bond is pulled far apart or another bond
    is clearly stretched. Both limits were set AFTER seeing these 35 guesses; new reactions have to test them."""
    return (max(b["times_normal"] for b in state["bonds_that_must_change"]) <= 2.4
            and state["bonds_that_must_not_change"]["most_stretched"]["times_normal"] <= 1.15)


def pass_marks(questions, key) -> dict[str, int]:
    """How many answered questions three ways of not thinking get right."""
    known = [(q, key[q["id"]]["answer"] == "1") for q in questions if key[q["id"]]["answer"]]
    by_reaction: dict[str, list[bool]] = {}
    for q, worth in known:
        by_reaction.setdefault(q["id"].split("/")[0], []).append(worth)
    return {"answered": len(known),
            "always no": sum(not worth for _, worth in known),
            "plain rule": sum(plain_rule(q["state"]) == worth for q, worth in known),
            "knows the reaction only": sum(max(sum(v), len(v) - sum(v)) for v in by_reaction.values())}


def main() -> int:
    questions, key = build(), answers()
    with open(OUT / "questions.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)
    print(f"{len(questions)} questions -> {(OUT / 'questions.jsonl').relative_to(REPO)}")
    for label, value in (("worth refining", "1"), ("not worth refining", "0"), ("no answer yet", "")):
        print(f"  {label}: {sum(row['answer'] == value for row in key.values())}")
    marks = pass_marks(questions, key)
    print("right without thinking, out of", marks.pop("answered"))
    for how, n in marks.items():
        print(f"  {how}: {n}")
    fooled = [q["id"] for q in questions if key[q["id"]]["answer"] == "0" and plain_rule(q["state"])]
    print("bad guesses the plain rule lets through:", ", ".join(fooled))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
