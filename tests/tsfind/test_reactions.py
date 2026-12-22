"""The bond-change derivation is the pipeline's only inference from the user's input.

If it is wrong, everything downstream drives the wrong coordinate and screens the wrong distances,
so these tests pin it against the four reactions whose production runs are on record.
"""
from __future__ import annotations

import pytest

from tsfind import reactions as R

pytest.importorskip("rdkit", reason="bond-change derivation needs RDKit")

# What the four production runs actually drove, from the result documents.
# The second batch (2026-09-04, Si-N chemistry). No production runs yet; these pin the DERIVATION
# so a regression in bond-change parsing cannot silently redefine the problems.
BATCH2 = {
    "rxn5_ring6_sin_84": dict(atoms=84, breaking={(9, 27), (11, 75)}, forming={(9, 11), (27, 75)},
                              n_driven=2),   # ring substrate -> forming-only
    "rxn6_cage_sin_75": dict(atoms=75, breaking={(2, 7), (8, 66)}, forming={(2, 66), (7, 8)},
                             n_driven=2),
    "rxn7_dehydro_54": dict(atoms=54, breaking={(11, 39), (14, 45)}, forming={(11, 14), (39, 45)},
                            n_driven=4),     # acyclic -> all four
}


PRODUCTION = {
    "rxn1_acyclic_26": dict(atoms=26, breaking={(5, 24), (6, 10)}, forming={(5, 6), (10, 24)},
                            n_driven=4),
    "rxn2_ring4_open_27": dict(atoms=27, breaking={(1, 6), (9, 14)}, forming={(1, 14), (6, 9)},
                               n_driven=2),
    "rxn3_ring6_elim_33": dict(atoms=33, breaking={(5, 27), (6, 17)}, forming={(5, 6), (17, 27)},
                              n_driven=2),
    "rxn4_ring6_open_33": dict(atoms=33, breaking={(1, 10), (13, 18)}, forming={(1, 18), (10, 13)},
                             n_driven=2),
}


@pytest.mark.parametrize("name", sorted(PRODUCTION))
def test_bond_changes_match_production(name):
    rx = R.load(name)
    want = PRODUCTION[name]
    assert rx.n_atoms == want["atoms"]
    assert set(rx.breaking) == want["breaking"]
    assert set(rx.forming) == want["forming"]


@pytest.mark.parametrize("name", sorted(PRODUCTION))
def test_drive_policy_matches_production(name):
    """`auto` must reproduce the coordinate each production run actually used.

    Reaction 6 is the case that makes this non-trivial: its changing bonds are exocyclic, yet it was
    driven forming-only because the ring makes the compression shortcut unavailable.
    """
    rx = R.load(name)
    assert len(rx.drive_pairs("auto")) == PRODUCTION[name]["n_driven"]


def test_drive_policy_overrides():
    rx = R.load("rxn4_ring6_open_33")
    assert rx.drive_pairs("forming") == rx.forming
    assert rx.drive_pairs("all") == rx.changing
    with pytest.raises(ValueError):
        rx.drive_pairs("sideways")


def test_fingerprint_pairs_are_breaking_then_forming():
    rx = R.load("rxn4_ring6_open_33")
    assert rx.fingerprint_pairs == rx.breaking + rx.forming


def test_unmapped_atom_is_rejected():
    with pytest.raises(ValueError, match="unmapped"):
        R.reaction_from_smiles("bad", "[C:1]([H:2])([H:3])([H:4])O>>[C:1]([H:2])([H:3])[H:4].O")


def test_unknown_reaction_lists_alternatives():
    with pytest.raises(KeyError, match="available"):
        R.load("no_such_reaction")


def test_bond_scale_uses_covalent_radii():
    rx = R.load("rxn4_ring6_open_33")
    o_si = [p for p in rx.forming if set(rx.symbols[i - 1] for i in p) == {"O", "Si"}]
    assert o_si, "expected an O-Si bond to form in the ring opening"
    assert rx.bond_scale(o_si[0]) == pytest.approx(0.66 + 1.11)


@pytest.mark.parametrize("name", sorted(BATCH2))
def test_batch2_derivations(name):
    rx = R.load(name)
    want = BATCH2[name]
    assert rx.n_atoms == want["atoms"]
    assert set(rx.breaking) == want["breaking"]
    assert set(rx.forming) == want["forming"]
    assert len(rx.drive_pairs("auto")) == want["n_driven"]


def test_old_names_alias_to_new():
    assert R.load("rxn_ring_open_33").name == "rxn4_ring6_open_33"
    assert R.load("rxn4_acyclic_26").name == "rxn1_acyclic_26"
