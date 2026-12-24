"""The checks behind Jev A's questions. Run them on every new batch, before its answers are used.

    python scripts/jev_a_checks.py                 # seconds
    python scripts/jev_a_checks.py --energy rxn2_ring4_open_27 rxn4_ring6_open_33     # DFT, ~25 min on 4 cores

They are where the rules in jev_a_questions.py came from: that s0-s4 mean the same guess in the records and in
the files, which close atoms count as squeezed, which bonds are suspicious, where the plain rule's limits sit.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import jev_a_questions as J

from tsfind import reactions as R
from tsfind.ensemble import INTACT_FACTOR
from tsfind.geometry import EV, distances, perm_rmsd, read_xyz_frames

FAR = (2.0, 2.4, 3.0)                                          # changing bonds, times normal
STRETCHED = (1.05, 1.08, 1.10, 1.15, 1.20, 1.25, 1.30, 1.45)   # bonds that must not change, times normal

#: The numbers in records and file names from before 2026-09-04, and the reactions they mean today.
OLD_NUMBERS = {"rxn4": "rxn1_acyclic_26", "rxn5": "rxn2_ring4_open_27",
               "rxn6": "rxn3_ring6_elim_33", "rxn7": "rxn4_ring6_open_33"}


def short(name: str) -> str:
    return name.split("_")[0]


def numbering() -> list[tuple[str, int, int]]:
    """Every refined structure on record: its reaction, its number there, the number of the guess nearest to it.

    An answer copied to the wrong guess would spoil the set, and no other check would notice. The structures come
    from each run's checkpoint, not from its candidate_s*.xyz: those can be left over from an earlier run without
    a guess file, where s0 is the drive's own guess (runs/rxn7_dehydro_54/candidate_s0.xyz is one).
    """
    guesses = {name: read_xyz_frames(REPO / f"data/ts_samples/{name}.xyz") for name in R.available()}
    refined = []
    for path in sorted(REPO.glob("runs/*/checkpoint.npz")):
        z = np.load(path, allow_pickle=True)
        refined += [(path.parent.name, k, z[f"ens_x_{k}"]) for k in range(len(guesses[path.parent.name]))
                    if f"ens_x_{k}" in z.files]
    for path in sorted(REPO.glob("deliverable/vendor-level-wb97x/*_ts_s*.xyz")):
        refined.append((OLD_NUMBERS[short(path.name)], int(path.stem.rsplit("s", 1)[1]), read_xyz_frames(path)[0]))
    return [(name, k, int(np.argmin([perm_rmsd(g, x, R.load(name).symbols)[0] for g in guesses[name]])))
            for name, k, x in refined]


def squeezed() -> list[dict[str, list[str]]]:
    """Which guesses have unbonded atoms closer than TOUCHING, in three rounds that each excuse more pairs."""
    rounds: list[dict[str, list[str]]] = [{}, {}, {}]
    for name in R.available():
        rx = R.load(name)
        normal, close = J.endpoint_facts(rx)
        moving = {k for pair in rx.changing for k in pair}
        for i, x in enumerate(read_xyz_frames(REPO / f"data/ts_samples/{name}.xyz")):
            for pair in itertools.combinations(range(1, rx.n_atoms + 1), 2):
                d = distances(x, [pair])[0]
                if pair in normal or d >= J.TOUCHING * rx.bond_scale(pair):
                    continue
                text = "...".join(f"{rx.symbols[k - 1]}{k}" for k in pair) + f" {d:.2f} A"
                ring = moving.issuperset(pair)
                for found, excused in zip(rounds, (False, ring, ring or pair in close)):
                    if not excused:
                        found.setdefault(f"{name}/s{i}", []).append(text)
    return rounds


def measured_again() -> dict[str, list[tuple[tuple[int, int], str, str, float, float, float]]]:
    """Every bond of every guess: atom numbers, label, breaks/forms/stays, length now, in reactants, in products.

    Shares nothing with jev_a_questions.py (own xyz reader, bonds from RDKit, plain numpy), so a mistake there
    does not repeat itself here. Stops if a file's atoms are not in the equation's order, or if a comment line
    holds anything, because that could give the answer away.
    """
    from rdkit import Chem

    table = json.loads((REPO / "data/vendor_reactions/vendor_reactions.json").read_text(encoding="utf-8"))
    out = {}
    for path in sorted((REPO / "data/ts_samples").glob("*.xyz")):
        bundle = REPO / f"data/endpoints/{path.stem}.npz"
        z = np.load(bundle if bundle.exists() else REPO / f"runs/{path.stem}/checkpoint.npz", allow_pickle=True)
        bonds, ends, element = [], [], {}
        for side, smiles in zip(("react", "prod"), table["reactions"][path.stem]["smiles"].split(">>")):
            molecules = [Chem.MolFromSmiles(m, sanitize=False) for m in smiles.split(".")]
            maps = [sorted(a.GetAtomMapNum() for a in m.GetAtoms()) for m in molecules]
            element.update((a.GetAtomMapNum(), a.GetSymbol()) for m in molecules for a in m.GetAtoms())
            bonds.append({tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum())))
                          for m in molecules for b in m.GetBonds()})
            x = np.empty((len(element), 3))
            whole = [z[k] for k in (f"x_{side}", f"endpoint_{side}") if k in z.files]
            for i, atoms in enumerate(maps):
                part = whole[0].reshape(-1, 3)[np.array(atoms) - 1] if whole else z[f"frag_{side}_{i}_x"]
                x[np.array(atoms) - 1] = np.reshape(part, (-1, 3))
            ends.append(x)
        lines = path.read_text().splitlines()
        n = int(lines[0])
        for i in range(len(lines) // (n + 2)):
            comment, *atoms = (line.split() for line in lines[i * (n + 2) + 1:(i + 1) * (n + 2)])
            if comment or [a[0] for a in atoms] != [element[k] for k in range(1, n + 1)]:
                raise ValueError(f"{path.name}, guess s{i}: comment not empty, or atoms not in the equation's order")
            now = np.array([[float(v) for v in a[1:4]] for a in atoms])
            rows = []
            for a, b in sorted(bonds[0] | bonds[1]):
                change = "stays" if (a, b) in bonds[0] & bonds[1] else "breaks" if (a, b) in bonds[0] else "forms"
                rows.append(((a, b), f"{element[a]}{a}-{element[b]}{b}", change,
                             *(float(np.linalg.norm(p[a - 1] - p[b - 1])) for p in (now, *ends))))
            out[f"{path.stem}/s{i}"] = rows
    return out


def largest_disagreement(questions, again) -> tuple[int, float]:
    """How many printed ratios were measured again, and the largest difference. Rounding alone allows 0.005."""
    apart = []
    for q in questions:
        ratio = {pair: (change, now / (right if change == "forms" else left))
                 for pair, _, change, now, left, right in again[q["id"]]}
        kept = [r for change, r in ratio.values() if change == "stays"]
        for b in q["state"]["bonds_that_must_change"]:
            pair = tuple(sorted(int(re.sub(r"\D", "", atom)) for atom in b["bond"].split("-")))
            apart.append(abs(b["times_normal"] - ratio[pair][1]) if ratio[pair][0] == b["change"] else np.inf)
        still = q["state"]["bonds_that_must_not_change"]
        apart += [abs(still["most_stretched"]["times_normal"] - max(kept)),
                  abs(still["most_squeezed"]["times_normal"] - min(kept))]
    return len(apart), max(apart)


def ordinary_change(again) -> tuple[float, str, str]:
    """The most that a bond which must not change differs between the two relaxed ends: ratio, reaction, bond."""
    return max((max(left, right) / min(left, right), guess.split("/")[0], label)
               for guess, rows in again.items() for _, label, change, _, left, right in rows if change == "stays")


def suspicious(again, over: float = 1.10) -> list[tuple[str, str, float, float, float]]:
    """The longest bond of each guess that must not change, if it is longer than at BOTH ends by that much."""
    out = []
    for guess, rows in again.items():
        _, label, now, left, right = max((now / max(left, right), label, now, left, right)
                                         for _, label, change, now, left, right in rows if change == "stays")
        if now > over * max(left, right):
            out.append((guess, label, now, left, right))
    return out


def limits(questions, key) -> dict[tuple[float, float], tuple[int, int]]:
    """For each pair of limits: bad guesses caught, good guesses lost."""
    out = {}
    for far, stretched in itertools.product(FAR, STRETCHED):
        caught = [key[q["id"]]["answer"] for q in questions
                  if max(b["times_normal"] for b in q["state"]["bonds_that_must_change"]) > far
                  or q["state"]["bonds_that_must_not_change"]["most_stretched"]["times_normal"] > stretched]
        out[far, stretched] = caught.count("0"), caught.count("1")
    return out


def project_limits(again, key) -> tuple[int, int]:
    """The same count for the limits tsfind already had, against summed covalent radii."""
    caught = []
    for guess, rows in again.items():
        rx = R.load(guess.split("/")[0])
        if any(now > (INTACT_FACTOR if change == "stays" else 2.4) * rx.bond_scale(pair)
               for pair, _, change, now, _, _ in rows):
            caught.append(key[guess]["answer"])
    return caught.count("0"), caught.count("1")


def product_energy(name: str) -> None:
    """Products minus separated reactants at the former setting, for an endpoint file without the products' energy.

    `esep` in that file is at the former setting, and energies of two settings must never be subtracted. Always
    run rxn2_ring4_open_27 first: its answer is published (-2.54 eV), so it tests program, setting and units.
    """
    from ts_finder.io.species import Species
    from ts_finder.method.backends import get_backend
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.gradient import energy_and_gradient

    if "." in R.load(name).smiles.split(">>")[1]:
        raise SystemExit(f"{name} has more than one product molecule: each needs its own calculation, far apart")
    start = time.time()
    z = np.load(REPO / f"data/endpoints/{name}.npz", allow_pickle=True)
    atoms = tuple((str(s), *map(float, p)) for s, p in zip(z["syms"], z["x_prod"].reshape(-1, 3)))
    former = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    e, g = energy_and_gradient(Species(0, atoms, 1), former, get_backend("cpu"))[:2]
    print(f"{name}: products {e:.5f} Ha, separated reactants {float(z['esep']):.5f} Ha, difference "
          f"{(e - float(z['esep'])) * EV:+.3f} eV | largest force {np.abs(g).max() / 0.52917721:.4f} Ha/A "
          f"(relaxed: below 0.005) | {time.time() - start:.0f} s", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--energy", nargs="+", metavar="REACTION", help="compute the reaction energy on DFT instead")
    args = ap.parse_args(argv)
    if args.energy:
        for name in args.energy:
            product_energy(name)
        return 0

    questions, key, again = J.build(), J.answers(), measured_again()
    matched = numbering()
    print(f"{len(matched)} refined structures on record, each nearest to the guess of its own number: "
          f"{all(k == nearest for _, k, nearest in matched)}")
    for name, k, nearest in matched:
        print(f"  {name}: record s{k}, nearest guess s{nearest}")

    count, apart = largest_disagreement(questions, again)
    print(f"\n{count} printed ratios measured again by other code: largest difference {apart:.3f} (rounding: 0.005)")

    print(f"\nunbonded atoms closer than {J.TOUCHING} x the covalent radii")
    for label, found in zip(("every pair", "without the four moving atoms among themselves",
                             "without pairs that sit as close in a relaxed endpoint"), squeezed()):
        print(f"  {label}: {len(found)} guesses")
        for guess, pairs in found.items():
            print(f"    {guess}: {'; '.join(pairs)}")
    for rx in map(R.load, R.available()):
        for a, b in sorted(J.endpoint_facts(rx)[1]):
            at = [f"{np.linalg.norm(mol[a] - mol[b]):.2f} A in the {side}"
                  for side, molecules in zip(("reactants", "products"), J.endpoint_molecules(rx).values())
                  for mol in molecules if {a, b} <= mol.keys()]
            print(f"  relaxed {rx.name}: {rx.symbols[a - 1]}{a}...{rx.symbols[b - 1]}{b} {', '.join(at)}")

    ratio, name, bond = ordinary_change(again)
    print(f"\nbonds that must not change differ by at most {ratio - 1:.1%} between the two ends ({name}, {bond})")
    print("longest of them in each guess, where it is over 1.10 x the length at both ends")
    for guess, bond, now, left, right in suspicious(again):
        print(f"  {guess}: {bond} now {now:.2f} A, reactants {left:.2f}, products {right:.2f}")

    answered = [row["answer"] for row in key.values() if row["answer"]]
    print(f"\nlimits: bad guesses caught of {answered.count('0')} / good guesses lost of {answered.count('1')}")
    caught, lost = project_limits(again, key)
    print(f"  limits tsfind already had (covalent radii, 2.4 and 1.45): {caught} / {lost}")
    table = limits(questions, key)
    print("  kept bond, times normal " + "".join(f"{s:>9.2f}" for s in STRETCHED))
    for far in FAR:
        print(f"    changing bond > {far}   " + "".join(f"{table[far, s][0]:>5} / {table[far, s][1]}" for s in STRETCHED))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
