"""P18b: which way the reaction mode moves at the reference level, without a GPU.

Certifying a transition state needs the whole DFT Hessian, because certifying counts. Asking which way
its strongest mode moves does not: the lowest eigenvector comes out of a handful of Hessian-vector
products (Davidson, started from the GFN2-xTB Hessian), each of them two DFT gradients. Same surface as
stage 5, on PySCF's CPU path. NO count is made here and none may be read off it.

Two checks come with every answer. The residual |Hv - lambda v| says how converged the mode is, and the
same products give the imaginary frequency, which has to match the published one.

    python research/study/p18b_reference_mode.py                                   # table, from the archive
    python research/study/p18b_reference_mode.py --measure rxn1_acyclic_26 deliverable/vendor-level-wb97x/rxn4_ts_s0.xyz

Measuring takes ~7 min per product at 26 atoms and ~13 min at 33 (4 cores, 12 GB of memory); it needs
rdkit, tblite, ase and pyscf-dispersion on top of the core dependencies, and resumes if interrupted.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

N_PARALLEL = int(os.environ.get("N_PARALLEL", 2))     # the + and - displacement side by side
os.environ.setdefault("OMP_NUM_THREADS", str(max(1, os.cpu_count() // N_PARALLEL)))

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
DATA = REPO / "docs/results/data"
PUBLISHED = {"rxn1_acyclic_26": "rxn4", "rxn2_ring4_open_27": "rxn5",     # expected_values.json keeps
             "rxn3_ring6_elim_33": "rxn6", "rxn4_ring6_open_33": "rxn7"}  # the pre-2026-09 numbering

STEP = 0.02                                           # A, largest displacement of any one atom
TO_CM = 2720.23                                       # sqrt(Ha/A^2/amu) to cm^-1


def archive(name: str) -> Path:
    return DATA / f"mode_direction_reference_{name}.npz"


def gradient(symbols, x, dm0):
    """Reference-level gradient (Ha/A) and density matrix, warm-started from `dm0`."""
    from tsfind.surfaces import REFERENCE_LEVEL
    from ts_finder.io.species import Species
    from ts_finder.method.backends import get_backend
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.gradient import energy_and_gradient

    atoms = tuple((s, *map(float, p)) for s, p in zip(symbols, x.reshape(-1, 3)))
    _, g, dm = energy_and_gradient(Species(0, atoms, 1), MethodConfig(**REFERENCE_LEVEL),
                                   get_backend("cpu"), dm0=dm0, return_dm=True)
    return g.reshape(-1) / 0.52917721, dm


def strongest_mode(x, masses, S, HS):
    """Lowest mode inside span(S): (eigenvalue, unit vector, residual vector, frequency in cm^-1)."""
    from atomistic_foundation.saddle.verify import _trans_rot_basis

    T = _trans_rot_basis(x)
    A = S @ HS.T
    A = (A + A.T) / 2
    lam, C = np.linalg.eigh(A)
    v = S.T @ C[:, 0]
    r = HS.T @ C[:, 0]
    r = r - T @ (T.T @ r) - lam[0] * v

    B = np.vstack([S, T.T])                           # frequency: same products, mass-weighted; at a
    HB = np.zeros((len(B), len(B)))                   # stationary point H is zero on translations and
    HB[:len(S), :len(S)] = A                          # rotations, so they join the basis for free
    L = np.linalg.inv(np.linalg.cholesky((B * masses) @ B.T))
    w2 = np.linalg.eigvalsh(L @ HB @ L.T)[0]
    return lam[0], v, r, float(np.sign(w2) * np.sqrt(abs(w2)) * TO_CM)


def measure(name: str, geometry: str, max_products: int = 12, tol: float = 0.01) -> None:
    from ase.data import atomic_masses, atomic_numbers

    from atomistic_foundation.saddle.verify import _fd_hessian, _trans_rot_basis
    from tsfind import reactions
    from tsfind.geometry import read_xyz
    from tsfind.modes import describe_mode
    from tsfind.surfaces import make_surface

    rx = reactions.load(name)
    symbols, x = read_xyz(REPO / geometry)
    if symbols != rx.symbols:
        raise SystemExit(f"{geometry} is not in the map order of {name}")
    x = np.asarray(x, float).reshape(-1)
    n, out, t0 = len(x), archive(name), time.time()
    masses = np.repeat([atomic_masses[atomic_numbers[s]] for s in symbols], 3)

    H0 = _fd_hessian(make_surface("gfn2", symbols), x, 0.01)
    T = _trans_rot_basis(x)
    P = np.eye(n) - T @ T.T
    kappa, W = np.linalg.eigh(P @ H0 @ P)
    P_mw = np.eye(n) - (lambda q: q @ q.T)(np.linalg.qr(T * np.sqrt(masses)[:, None])[0])
    start_mw = np.linalg.eigh(P_mw @ (H0 / np.sqrt(np.outer(masses, masses))) @ P_mw)[1][:, 0]
    todo = [W[:, 0], start_mw / np.sqrt(masses)]      # GFN2's own answer, plain and mass-weighted

    S, HS = np.zeros((0, n)), np.zeros((0, n))
    if out.exists():
        old = np.load(out)
        S, HS = old["S"], old["HS"]
        todo = todo[len(S):]
    g0, dm = gradient(symbols, x, None)
    print(f"{name}: largest force on an atom {np.linalg.norm(g0.reshape(-1, 3), axis=1).max():.4f} Ha/A")

    # spawn, because a fork after OpenMP has started its threads hangs in the child
    with ProcessPoolExecutor(N_PARALLEL, mp_context=get_context("spawn")) as pool:
        while True:
            if todo:
                s = P @ todo.pop(0)
                for _ in range(2):
                    s = s - S.T @ (S @ s)
                s /= np.linalg.norm(s)
                h = STEP / np.linalg.norm(s.reshape(-1, 3), axis=1).max()
                plus, minus = (pool.submit(gradient, symbols, x + sign * h * s, dm) for sign in (1, -1))
                S = np.vstack([S, s])
                HS = np.vstack([HS, (plus.result()[0] - minus.result()[0]) / (2 * h)])
                np.savez_compressed(
                    out, x=x, symbols=np.array(symbols), masses=masses, S=S, HS=HS, geometry=geometry,
                    note="Reference-level Hessian-vector products HS = H S (Ha/A^2) at the certified "
                         "geometry x, S orthonormal. Enough for the strongest mode and its direction, "
                         "NOT for a count. Written by research/study/p18b_reference_mode.py for "
                         "docs/results/2026-12-23-mode-direction-check.md.")
            lam, v, r, cm = strongest_mode(x, masses, S, HS)
            d = describe_mode(rx, x, v, lam)
            print(f"[{time.time() - t0:6.0f} s] {len(S)} products: mode {lam:+.4f}, residual "
                  f"{np.linalg.norm(r):.4f}, alignment {d.alignment:.3f}, {cm:+.1f} cm-1", flush=True)
            if not todo:
                if np.linalg.norm(r) < tol or len(S) >= max_products:
                    break
                gap = kappa - lam                     # Davidson step, preconditioned by GFN2-xTB
                todo = [-W @ ((W.T @ r) / np.where(np.abs(gap) < 0.05, 0.05, gap))]


def table() -> None:
    from tsfind import reactions
    from tsfind.modes import describe_mode

    published = json.loads((REPO / "deliverable/vendor-level-wb97x/expected_values.json").read_text())
    print("| transition state | products | mode (Ha/A^2) | residual | cm^-1, here | cm^-1, published | "
          "alignment | share | bonds |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, old in PUBLISHED.items():
        if not archive(name).exists():
            continue
        z = np.load(archive(name))
        lam, v, r, cm = strongest_mode(z["x"], z["masses"], z["S"], z["HS"])
        d = describe_mode(reactions.load(name), z["x"], v, lam)
        bonds = ", ".join(f"{b} {c:+.2f}" for b, c in {**d.breaking, **d.forming}.items())
        print(f"| {name} | {len(z['S'])} | {lam:+.4f} | {np.linalg.norm(r):.4f} | {cm:+.1f} | "
              f"{published[old]['imag_cm']:+.1f} | {d.alignment:.2f} | {d.reacting_share:.0%} | {bonds} |")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--measure":
        measure(*sys.argv[2:])
    table()
