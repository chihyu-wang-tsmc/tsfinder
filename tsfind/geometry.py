"""Geometry utilities: permutation-invariant RMSD, bond fingerprints, XYZ I/O.

`perm_rmsd` is not a convenience. The Born-Oppenheimer surface is exactly invariant under
permutation of identical nuclei, so two coordinate arrays differing only in which index sits where
are the SAME structure; an index-wise RMSD once reported 2.45 A for a pair that is 1.33 A apart and
produced a wrong conclusion in this project. Use this everywhere two geometries are compared.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

BOHR = 0.529177210903
EV = 27.211386245988


def _kabsch_R(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(a.T @ b)
    return Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T


def perm_rmsd(xa, xb, syms, n_restart: int = 8, seed: int = 0) -> tuple[float, np.ndarray]:
    """RMSD of `xa` onto `xb`, minimised over rotation, translation and same-element permutation.

    Alternates Kabsch alignment with a Hungarian assignment computed independently within each
    element class (cross-element matching would change the molecule). This is a local optimum of a
    hard problem, so a SMALL value is conclusive — an explicit permutation and rotation is exhibited
    — while a LARGE value only means "these starts found nothing better". `n_restart` random
    orientations make the large answer less weak.

    Returns (rmsd, permutation). Callers almost always want `[0]`.
    """
    A0 = np.asarray(xa, float).reshape(-1, 3)
    A0 = A0 - A0.mean(0)
    B = np.asarray(xb, float).reshape(-1, 3)
    B = B - B.mean(0)
    if A0.shape != B.shape:
        raise ValueError(f"geometry shape mismatch: {A0.shape} vs {B.shape}")
    syms = np.asarray(syms)
    classes = [np.where(syms == s)[0] for s in np.unique(syms)]
    rng = np.random.default_rng(seed)
    best, best_perm = np.inf, None
    for t in range(n_restart):
        if t == 0:
            R = np.eye(3)                    # identity first: the common case is already aligned
        else:
            Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            R = Q * np.sign(np.linalg.det(Q))
        A = A0 @ R.T
        perm = np.arange(len(B))
        for _ in range(50):
            new = perm.copy()
            for idx in classes:
                C = np.linalg.norm(A[idx][:, None] - B[idx][None, :], axis=-1) ** 2
                r, c = linear_sum_assignment(C)
                new[idx[c]] = idx[r]
            A = A @ _kabsch_R(A[new], B).T
            if np.array_equal(new, perm):
                perm = new
                break
            perm = new
        v = float(np.sqrt(np.mean(np.sum((A[perm] - B) ** 2, axis=1))))
        if v < best:
            best, best_perm = v, perm
    return best, best_perm


def distances(x, pairs: Iterable[tuple[int, int]]) -> list[float]:
    """Bond lengths for 1-BASED atom-map index pairs — the convention the vendor mappings use."""
    p = np.asarray(x, float).reshape(-1, 3)
    return [float(np.linalg.norm(p[a - 1] - p[b - 1])) for a, b in pairs]


def fingerprint(x, pairs: Iterable[tuple[int, int]], nd: int = 3) -> list[float]:
    """Rounded reaction-coordinate fingerprint.

    Displacement tests belong on THIS, not on a Cartesian norm: a spectator methyl rotor can move a
    Cartesian norm by 0.3 A while the reaction coordinate has not moved at all, and that once made a
    perfectly good minimum look like a non-species.
    """
    return [round(d, nd) for d in distances(x, pairs)]


def read_xyz(path) -> tuple[tuple[str, ...], np.ndarray]:
    """Read a single-frame XYZ. Returns (symbols, flat coordinates in Angstrom)."""
    lines = [l.rstrip("\n") for l in open(path)]
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    n = int(lines[i].split()[0])
    body = lines[i + 2:i + 2 + n]
    if len(body) < n:
        raise ValueError(f"{path}: declared {n} atoms, found {len(body)}")
    syms = tuple(b.split()[0] for b in body)
    x = np.array([[float(v) for v in b.split()[1:4]] for b in body], float).reshape(-1)
    return syms, x


def read_xyz_frames(path) -> list[np.ndarray]:
    """Read a multi-frame XYZ (e.g. a generator's sample set). Returns a list of (n,3) arrays."""
    frames, lines, i = [], [l.rstrip("\n") for l in open(path)], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        frames.append(np.array([[float(v) for v in b.split()[1:4]]
                                for b in lines[i + 2:i + 2 + n]], float))
        i += 2 + n
    return frames


def write_xyz(path, syms: Sequence[str], x, comment: str = "") -> None:
    p = np.asarray(x, float).reshape(-1, 3)
    with open(path, "w") as fh:
        fh.write(f"{len(syms)}\n{comment}\n")
        for s, r in zip(syms, p):
            fh.write(f"{s:2s} {r[0]:14.8f} {r[1]:14.8f} {r[2]:14.8f}\n")
