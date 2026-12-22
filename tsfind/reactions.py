"""Reaction definitions: mapped SMILES in, changing bonds and a drive policy out.

The pipeline's only manual input is the atom mapping. Everything downstream — which bonds break,
which form, which coordinate to drive, and which distances the connectivity screen reads — is
derived here, so a new reaction is a SMILES string and nothing else.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# Cordero covalent radii (A). Used to decide "is this bond formed?" in a way that transfers across
# element pairs, instead of the per-reaction distance thresholds the study scripts hard-coded.
COVALENT_RADII = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39,
}

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_REACTIONS = REPO_ROOT / "data" / "vendor_reactions" / "vendor_reactions.json"


@dataclass(frozen=True)
class Reaction:
    """A reaction the pipeline can run, with everything derived from its mapped SMILES."""

    name: str
    smiles: str
    symbols: tuple[str, ...]                     # indexed by atom-map number - 1
    breaking: tuple[tuple[int, int], ...]        # 1-based map-number pairs
    forming: tuple[tuple[int, int], ...]
    has_ring: bool                               # does either reactant fragment contain a ring?
    ring_changing: bool                          # is a CHANGING bond itself part of a ring?
    n_atoms: int
    metadata: dict = field(default_factory=dict)

    @property
    def changing(self) -> tuple[tuple[int, int], ...]:
        return self.breaking + self.forming

    @property
    def fingerprint_pairs(self) -> tuple[tuple[int, int], ...]:
        """Distances the connectivity screen reads: breaking bonds first, then forming."""
        return self.changing

    def drive_pairs(self, policy: str = "auto") -> tuple[tuple[int, int], ...]:
        """Which bonds the restrained drive pulls.

        The principle is "pick a coordinate that no NON-REACTIVE shortcut can satisfy", and the two
        shortcuts this family actually exhibits are:

        * a floppy ACYCLIC substrate fakes progress by simply compressing the two molecules
          together, so every changing bond must be restrained (reaction 4 cost a wasted refinement
          to learn this);
        * a RING substrate given restrained ring bonds tears the ring open without the other reagent
          participating, so ring bonds stay FREE and only the forming bonds are driven (reaction 5
          cost another).

        `auto` therefore keys on **whether the substrate contains a ring at all**, not on whether a
        changing bond happens to lie in one. That is what reproduces all four production runs:
        reaction 6 breaks two exocyclic bonds yet was driven forming-only, because its six-ring is
        rigid enough that the compression shortcut is unavailable.

        This is a rule induced from four reactions with a stated mechanism, not a theorem — pass
        `policy="all"` or `"forming"` to override it, and check the free diagnostic afterwards: at a
        genuine four-centre guess **every** changing bond sits at an intermediate length.
        """
        if policy == "forming":
            return self.forming
        if policy == "all":
            return self.changing
        if policy != "auto":
            raise ValueError(f"unknown drive policy {policy!r}")
        return self.forming if self.has_ring else self.changing

    def bond_scale(self, pair: tuple[int, int]) -> float:
        """Sum of covalent radii for a map-number pair — the natural length scale of that bond."""
        a, b = pair
        try:
            return COVALENT_RADII[self.symbols[a - 1]] + COVALENT_RADII[self.symbols[b - 1]]
        except KeyError as exc:                       # unknown element: refuse rather than guess
            raise KeyError(f"no covalent radius for element {exc.args[0]!r} in {self.name}") from exc


def _bond_map(smiles: str) -> tuple[dict[frozenset[int], float], dict[int, str], set[frozenset[int]]]:
    """Bonds keyed by atom-map number, symbols by map number, and the set of ring bonds."""
    from rdkit import Chem

    bonds: dict[frozenset[int], float] = {}
    symbols: dict[int, str] = {}
    ring_bonds: set[frozenset[int]] = set()
    for frag in smiles.split("."):
        mol = Chem.MolFromSmiles(frag, sanitize=False)
        if mol is None:
            raise ValueError(f"RDKit could not parse fragment {frag!r}")
        Chem.SanitizeMol(mol)
        for atom in mol.GetAtoms():
            n = atom.GetAtomMapNum()
            if n == 0:
                raise ValueError(f"unmapped atom {atom.GetSymbol()} in {frag!r} — "
                                 "every atom needs a map number")
            symbols[n] = atom.GetSymbol()
        for bond in mol.GetBonds():
            key = frozenset((bond.GetBeginAtom().GetAtomMapNum(),
                             bond.GetEndAtom().GetAtomMapNum()))
            bonds[key] = bond.GetBondTypeAsDouble()
            if bond.IsInRing():
                ring_bonds.add(key)
    return bonds, symbols, ring_bonds


def reaction_from_smiles(name: str, smiles: str, metadata: dict | None = None) -> Reaction:
    """Derive breaking/forming bonds and the ring flag from a mapped reaction SMILES.

    Hydrogens are explicit in the vendor mappings. If a mapping ever arrives with implicit H, the
    H-transfer bond is invisible by construction (canonical SMILES holds hydrogens implicitly) and
    must be recovered from per-heavy-atom H-count deltas before calling this — see the RXNMapper
    feasibility note in docs/results/2026-07-25-rxnmapper-feasibility.md.
    """
    left, right = smiles.split(">>")
    r_bonds, r_syms, r_rings = _bond_map(left)
    p_bonds, p_syms, _ = _bond_map(right)
    if set(r_syms) != set(p_syms):
        missing = set(r_syms) ^ set(p_syms)
        raise ValueError(f"{name}: atom maps differ between sides: {sorted(missing)}")
    for n, s in r_syms.items():
        if p_syms[n] != s:
            raise ValueError(f"{name}: map {n} is {s} on the left and {p_syms[n]} on the right")

    breaking = sorted(tuple(sorted(k)) for k in r_bonds.keys() - p_bonds.keys())
    forming = sorted(tuple(sorted(k)) for k in p_bonds.keys() - r_bonds.keys())
    if not forming:
        raise ValueError(f"{name}: no bond is formed — nothing to drive")
    ring_changing = bool(r_rings & (r_bonds.keys() - p_bonds.keys()))

    maps = sorted(r_syms)
    if maps != list(range(1, len(maps) + 1)):
        raise ValueError(f"{name}: atom maps must be 1..N with no gaps; got {maps[:5]}…")

    return Reaction(
        name=name,
        smiles=smiles,
        symbols=tuple(r_syms[n] for n in maps),
        breaking=tuple(breaking),
        forming=tuple(forming),
        has_ring=bool(r_rings),
        ring_changing=ring_changing,
        n_atoms=len(maps),
        metadata=metadata or {},
    )


@lru_cache(maxsize=1)
def _bundled_payload() -> dict:
    if not BUNDLED_REACTIONS.exists():
        return {"reactions": {}}
    return json.loads(BUNDLED_REACTIONS.read_text())


def available() -> list[str]:
    """Names of the reactions bundled with the package."""
    return sorted(_bundled_payload().get("reactions", {}))


#: 2026-09-04 renumbering: the original four problems became rxn1-4, the second batch rxn5-7.
#: Old names keep working -- run directories, dated result documents and shell history use them.
ALIASES = {
    "rxn4_acyclic_26": "rxn1_acyclic_26",
    "rxn5_ring4_open_27": "rxn2_ring4_open_27",
    "rxn_ring6_elim_33": "rxn3_ring6_elim_33",
    "rxn_ring_open_33": "rxn4_ring6_open_33",
}


def load(name: str) -> Reaction:
    """Load a bundled reaction by name (old names alias to the 2026-09 renumbering), or a mapped
    SMILES string given directly."""
    name = ALIASES.get(name, name)
    payload = _bundled_payload().get("reactions", {})
    if name in payload:
        entry = payload[name]
        return reaction_from_smiles(name, entry["smiles"], metadata=entry)
    if ">>" in name:
        return reaction_from_smiles("custom", name)
    raise KeyError(f"unknown reaction {name!r}; available: {', '.join(available()) or '(none)'}")


def level_of_theory() -> str:
    return _bundled_payload().get("level_of_theory", "unspecified")
