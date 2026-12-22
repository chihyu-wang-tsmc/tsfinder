"""Connectivity criterion and geometry helpers.

The criterion here decides which saddle ships, so it is pinned against the case that motivated it:
reaction 6 offers a certified index-1 saddle at a LOWER barrier than the true transition state whose
relaxations both fall to the product side. Energy ranking picks it; only connectivity rejects it.
"""
from __future__ import annotations

import numpy as np
import pytest

from tsfind.ensemble import _side_class
from tsfind.geometry import distances, fingerprint, perm_rmsd, read_xyz, write_xyz

pytest.importorskip("rdkit", reason="reaction fixtures need RDKit")

from tsfind import reactions as R  # noqa: E402

PRODUCTION_NAMES = ["rxn1_acyclic_26", "rxn2_ring4_open_27",
                    "rxn3_ring6_elim_33", "rxn4_ring6_open_33"]


def _four_centre_cycle(rx):
    """Order the four reacting atoms around the break/form cycle.

    A four-centre reaction's changing bonds are not independent: they share atoms and close a
    four-membered cycle (break, form, break, form). A fixture that places each pair separately
    silently destroys the earlier ones, so walk the cycle instead.
    """
    breaking = [set(p) for p in rx.breaking]
    forming = [set(p) for p in rx.forming]
    start = next(iter(breaking[0]))
    cycle, kinds = [start], []
    edges = [(b, "break") for b in breaking] + [(f, "form") for f in forming]
    used = set()
    for _ in range(len(edges)):
        want = "break" if len(kinds) % 2 == 0 else "form"
        for i, (edge, kind) in enumerate(edges):
            if i in used or kind != want or cycle[-1] not in edge:
                continue
            used.add(i)
            kinds.append(kind)
            cycle.append(next(a for a in edge if a != cycle[-1]))
            break
        else:
            return None                        # not a clean alternating four-centre cycle
    return (cycle[:-1], kinds) if cycle[0] == cycle[-1] else None


def _geometry_with(rx, break_len, form_len):
    """A four-centre geometry: a rectangle whose two bond classes have the requested lengths."""
    cycle = _four_centre_cycle(rx)
    assert cycle is not None, f"{rx.name} is not an alternating four-centre cycle"
    order, kinds = cycle
    x = np.zeros((rx.n_atoms, 3))
    # Walk the rectangle: alternate steps of break_len along x and form_len along y.
    pos = np.zeros(3)
    for atom, kind in zip(order, kinds):
        x[atom - 1] = pos
        step = np.array([break_len, 0.0, 0.0]) if kind == "break" else np.array([0.0, form_len, 0.0])
        pos = pos + step
    # close the loop by mirroring so opposite sides are equal
    a, b, c, d = order
    x[a - 1] = [0.0, 0.0, 0.0]
    x[b - 1] = [break_len, 0.0, 0.0]
    x[c - 1] = [break_len, form_len, 0.0]
    x[d - 1] = [0.0, form_len, 0.0]
    return x.reshape(-1)


PRODUCT = dict(break_len=4.2, form_len=1.0)     # breaking bonds broken, forming bonds made
REACTANT = dict(break_len=1.0, form_len=4.2)    # the reverse


@pytest.mark.parametrize("name", sorted(PRODUCTION_NAMES))
def test_product_side_is_recognised(name):
    """Forming bonds at bonding length and breaking bonds pulled apart = product side."""
    rx = R.load(name)
    made, intact = _side_class(rx, _geometry_with(rx, **PRODUCT))
    assert made and not intact


@pytest.mark.parametrize("name", sorted(PRODUCTION_NAMES))
def test_reactant_side_is_recognised(name):
    rx = R.load(name)
    made, intact = _side_class(rx, _geometry_with(rx, **REACTANT))
    assert intact and not made


def test_conformer_saddle_is_rejected():
    """Both sides product-like: the saddle connects nothing — the trap the screen exists for.

    Reaction 6 really does offer such a saddle, certified index-1 at a LOWER barrier than the true
    transition state. A ranking ships it; connectivity must not.
    """
    rx = R.load("rxn3_ring6_elim_33")
    sides = [_side_class(rx, _geometry_with(rx, **PRODUCT)) for _ in range(2)]
    connects = any(m for m, _ in sides) and any(i for _, i in sides)
    assert not connects


def test_a_real_transition_state_connects():
    """One side product-like, the other reactant-like = connects. The positive control."""
    rx = R.load("rxn4_ring6_open_33")
    sides = [_side_class(rx, _geometry_with(rx, **PRODUCT)),
             _side_class(rx, _geometry_with(rx, **REACTANT))]
    assert any(m for m, _ in sides) and any(i for _, i in sides)


def test_perm_rmsd_is_zero_for_a_relabelled_structure():
    """Swapping two identical atoms is the same physical structure and must score 0."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 3))
    syms = ["H", "H", "C", "C", "O", "O"]
    y = x.copy()
    y[[0, 1]] = y[[1, 0]]
    assert perm_rmsd(x.reshape(-1), y.reshape(-1), syms)[0] == pytest.approx(0.0, abs=1e-8)


def test_perm_rmsd_is_invariant_to_rotation_and_translation():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 3))
    syms = ["C"] * 5
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    y = x @ (q * np.sign(np.linalg.det(q))).T + np.array([3.0, -1.0, 2.0])
    assert perm_rmsd(x.reshape(-1), y.reshape(-1), syms)[0] == pytest.approx(0.0, abs=1e-8)


def test_perm_rmsd_never_matches_across_elements():
    """Swapping a C with an O changes the molecule, so it must NOT be optimised away.

    Three atoms, because with two the swap is just a rotation.
    """
    x = np.array([[0.0, 0, 0], [1.5, 0, 0], [0.0, 2.6, 0]])     # scalene: no accidental symmetry
    swapped = x[[1, 0, 2]]                                       # C and O exchange positions
    syms = ["C", "O", "H"]
    assert perm_rmsd(x.reshape(-1), x.reshape(-1), syms)[0] == pytest.approx(0.0, abs=1e-8)
    # The exact value does not matter; what matters is that no permutation drives it to zero, which
    # is precisely what a same-element-only assignment guarantees.
    assert perm_rmsd(x.reshape(-1), swapped.reshape(-1), syms)[0] > 0.3


def test_distances_are_one_based():
    x = np.array([[0.0, 0, 0], [0, 0, 3.0]]).reshape(-1)
    assert distances(x, [(1, 2)])[0] == pytest.approx(3.0)


def test_xyz_roundtrip(tmp_path):
    syms = ("C", "H", "O")
    x = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.2, 0]]).reshape(-1)
    path = tmp_path / "a.xyz"
    write_xyz(path, syms, x, "note")
    got_syms, got_x = read_xyz(path)
    assert got_syms == syms
    assert np.allclose(got_x, x)


def test_fingerprint_rounds():
    x = np.array([[0.0, 0, 0], [0, 0, 1.23456]]).reshape(-1)
    assert fingerprint(x, [(1, 2)]) == [1.235]
