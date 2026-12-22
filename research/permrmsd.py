"""Permutation-invariant RMSD between two geometries with the same composition.

Why this and not plain RMSD. The Born-Oppenheimer PES is invariant under permutation of IDENTICAL
nuclei: E(P.x) = E(x) exactly, for any P that permutes atoms of the same element. So two coordinate
arrays that differ only in which index sits at which position are THE SAME physical structure, and
a plain index-wise RMSD -- which is what the 2026-07-29 "different conformers, 14.1 A apart" note
used -- can report a huge distance for structures that are in fact identical.

Method: alternate Kabsch alignment with a Hungarian assignment computed independently within each
element class (cross-element matching is forbidden -- that would change the molecule). Iterate to a
fixed point. This is a local optimum of a hard problem, so a SMALL value is conclusive (an explicit
permutation + rotation is exhibited) while a LARGE value is only "this start did not find one".
Run from several random starts to make the large answer less weak.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def _kabsch_R(a, b):
    U, _, Vt = np.linalg.svd(a.T @ b)
    return Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T


def perm_rmsd(xa, xb, syms, n_restart=8, seed=0):
    """RMSD of xa onto xb minimised over rotation, translation and same-element permutation."""
    A0 = xa.reshape(-1, 3) - xa.reshape(-1, 3).mean(0)
    B = xb.reshape(-1, 3) - xb.reshape(-1, 3).mean(0)
    syms = np.asarray(syms)
    classes = [np.where(syms == s)[0] for s in np.unique(syms)]
    rng = np.random.default_rng(seed)
    best, best_perm = np.inf, None
    for t in range(n_restart):
        # restart 0 is the identity orientation; the rest are random rotations, because the
        # alternation is a local optimisation and a bad initial frame locks in a bad assignment
        if t == 0:
            R = np.eye(3)
        else:
            Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            R = Q * np.sign(np.linalg.det(Q))
        A = A0 @ R.T
        perm = np.arange(len(B))
        for _ in range(50):
            new = perm.copy()
            for idx in classes:                      # assignment WITHIN each element only
                C = np.linalg.norm(A[idx][:, None] - B[idx][None, :], axis=-1) ** 2
                r, c = linear_sum_assignment(C)
                new[idx[c]] = idx[r]                 # new[j] = index of A matched to B's atom j
            R2 = _kabsch_R(A[new], B)
            A = A @ R2.T
            if np.array_equal(new, perm):
                perm = new
                break
            perm = new
        v = float(np.sqrt(np.mean(np.sum((A[perm] - B) ** 2, axis=1))))
        if v < best:
            best, best_perm = v, perm
    return best, best_perm


if __name__ == "__main__":
    ROOT = "/home/mcc/tsml-tsmc/.scratch"
    ep = np.load(f"{ROOT}/rxn6/endpoints.npz", allow_pickle=True)
    syms = np.array(ep["syms"].tolist())
    x_ad = np.load(f"{ROOT}/rxn6_intermediate.npz")["x"]          # s4 reverse-IRC adduct, +0.846
    x_c = np.load(f"{ROOT}/rxn6/irc_forward.npy")                 # published contact pair
    st = dict(np.load(f"{ROOT}/rxn6_inward.npz", allow_pickle=True))

    def plain(a, b):
        A = a.reshape(-1, 3) - a.reshape(-1, 3).mean(0)
        B = b.reshape(-1, 3) - b.reshape(-1, 3).mean(0)
        return float(np.sqrt(np.mean(np.sum((A @ _kabsch_R(A, B).T - B) ** 2, axis=1))))

    cases = [("contact pair (published)", x_c), ("contact pair (relaxed, +0.030)", st["x_start"])]
    for n in range(len(st["targets"])):
        if f"x_{n}" in st:
            cases.append((f"drive point {n} (O-Si {st['targets'][n]:.2f}, "
                          f"{float(st[f'e_{n}']):+.3f} eV)", st[f"x_{n}"]))
    if "x_free" in st:
        cases.append((f"drive end, freely relaxed ({float(st['e_free']):+.3f} eV)", st["x_free"]))

    print(f"{'geometry':46s} {'plain':>8s} {'perm-inv':>9s}   (RMSD to the s4 adduct, A)")
    for label, x in cases:
        p = plain(x, x_ad)
        q, _ = perm_rmsd(x, x_ad, syms)
        print(f"{label:46s} {p:8.3f} {q:9.3f}")
