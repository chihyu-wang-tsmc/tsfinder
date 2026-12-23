"""P18b: which way the reaction mode moves at the reference level, without a GPU.

Certifying a transition state needs the whole DFT Hessian, because certifying counts. Asking which way
its strongest mode moves does not: the lowest eigenvector comes out of a handful of Hessian-vector
products (Davidson, started from the GFN2-xTB Hessian), each of them two DFT gradients. Same level as
stage 5, on PySCF's CPU path. NO count is made here and none may be read off it.

The same products, mass-weighted, give the imaginary frequency. That is the check on the whole
exercise: it has to land on the published one, which came from a full analytic Hessian on a GPU.

    python research/study/p18b_reference_mode.py                      # table, from the archive
    python research/study/p18b_reference_mode.py --measure rxn1_acyclic_26 \\
        deliverable/vendor-level-wb97x/rxn4_ts_s0.xyz

On 4 cores a product takes ~6 min at 26 atoms and ~12 min at 33, where a 16 GB machine also needs
N_PARALLEL=1. Interrupted runs resume. Needs rdkit, tblite, ase and pyscf-dispersion on top of the core
dependencies.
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
PUBLISHED = {"rxn1_acyclic_26": "rxn4", "rxn2_ring4_open_27": "rxn5",     # expected_values.json keeps
             "rxn3_ring6_elim_33": "rxn6", "rxn4_ring6_open_33": "rxn7"}  # the pre-2026-09 numbering

STEP = 0.02                                           # A, largest displacement of any one atom
MAX_TURN, MAX_CHANGE = 0.05, 0.01                     # converged: the next step would turn the mode by
                                                      # less than 3 degrees and change mu by under 1 %
TO_CM = 2720.23                                       # sqrt(Ha/A^2/amu) to cm^-1


def archive(name: str) -> Path:
    return REPO / f"docs/results/data/mode_direction_reference_{name}.npz"


def gradient(symbols, x, dm0=None):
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


def lowest_mode(x, S, HS, weight):
    """Lowest solution of H u = mu W u inside span(S): mu, u, and the residual H u - mu W u.

    W = 1 is the project's Cartesian mode; W = masses makes mu the squared frequency. u is normalised
    in W. Translations and rotations join the basis for free: H is zero on them at a stationary point.
    """
    from atomistic_foundation.saddle.verify import _trans_rot_basis

    T = _trans_rot_basis(x).T
    B, HB = np.vstack([S, T]), np.vstack([HS - (HS @ T.T) @ T, np.zeros_like(T)])
    A = B @ HB.T
    L = np.linalg.inv(np.linalg.cholesky((B * weight) @ B.T))
    mu, C = np.linalg.eigh(L @ ((A + A.T) / 2) @ L.T)
    c = L.T @ C[:, 0]
    return mu[0], B.T @ c, HB.T @ c - mu[0] * weight * (B.T @ c)


def to_cm(mu: float) -> float:
    return float(np.sign(mu) * np.sqrt(abs(mu)) * TO_CM)


def measure(name: str, geometry: str, max_products: int = 14) -> None:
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
    n, out, t0, dm = len(x), archive(name), time.time(), None
    masses = np.repeat([atomic_masses[atomic_numbers[s]] for s in symbols], 3)
    S = HS = np.zeros((0, n))
    if out.exists():
        S, HS = (np.load(out)[k] for k in ("S", "HS"))

    T = _trans_rot_basis(x)
    P = np.eye(n) - T @ T.T
    H0 = P @ _fd_hessian(make_surface("gfn2", symbols), x, 0.01) @ P
    # spawn, because a fork after OpenMP has started its threads hangs in the child
    with ProcessPoolExecutor(N_PARALLEL, mp_context=get_context("spawn")) as pool:
        for weight in (np.ones(n), masses):           # the mode first, then the frequency check
            q = 1 / np.sqrt(weight)
            k, W = np.linalg.eigh(H0 * np.outer(q, q))
            step = q * W[:, 0]                        # start from GFN2-xTB's own answer
            while True:
                if len(S):
                    mu, u, r = lowest_mode(x, S, HS, weight)
                    c = W.T @ (q * r)                 # Davidson step, preconditioned by GFN2-xTB
                    gap = np.maximum(k - mu, 0.3 * abs(mu))
                    step = -q * (W @ (c / gap))
                    turn, change = np.linalg.norm(c / gap), np.sum(c ** 2 / gap) / abs(mu)
                    what = (f"{to_cm(mu):+.1f} cm-1" if weight is masses else
                            f"mode {mu:+.4f}, alignment {describe_mode(rx, x, u, mu).alignment:.3f}")
                    print(f"[{time.time() - t0:6.0f} s] {len(S)} products: {what}; next step would turn "
                          f"it by {turn:.3f} rad and change mu by {change:.1%}", flush=True)
                    if (turn < MAX_TURN and change < MAX_CHANGE) or len(S) >= max_products:
                        break
                if dm is None:
                    g, dm = gradient(symbols, x)
                    print(f"{name}: largest force on an atom "
                          f"{np.linalg.norm(g.reshape(-1, 3), axis=1).max():.4f} Ha/A", flush=True)
                s = P @ step
                for _ in range(2):
                    s = s - S.T @ (S @ s)
                s /= np.linalg.norm(s)
                h = STEP / np.linalg.norm(s.reshape(-1, 3), axis=1).max()
                plus, minus = [pool.submit(gradient, symbols, x + sign * h * s, dm) for sign in (1, -1)]
                S = np.vstack([S, s])
                HS = np.vstack([HS, (plus.result()[0] - minus.result()[0]) / (2 * h)])
                np.savez_compressed(
                    out, x=x, symbols=np.array(symbols), masses=masses, S=S, HS=HS, geometry=geometry,
                    note="Hessian-vector products HS = H S (Ha/A^2, wB97X-D3(BJ)/6-311+G(d,p)) at the "
                         "certified geometry x, S orthonormal. Enough for the strongest mode and its "
                         "direction, NOT for a count. Written by research/study/p18b_reference_mode.py "
                         "for docs/results/2026-12-23-mode-direction-check.md.")


def table() -> None:
    from tsfind import reactions
    from tsfind.modes import describe_mode

    published = json.loads((REPO / "deliverable/vendor-level-wb97x/expected_values.json").read_text())
    print("| transition state | products | mode (Ha/A^2) | alignment | share | bonds, A per A along the mode "
          "| overlap with the GFN2-xTB mode | cm^-1 here | cm^-1 published |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, old in PUBLISHED.items():
        if archive(name).exists():
            z = np.load(archive(name))
            x, S, HS = z["x"], z["S"], z["HS"]
            mu, u, _ = lowest_mode(x, S, HS, np.ones(len(x)))
            d = describe_mode(reactions.load(name), x, u, mu)
            bonds = ", ".join(f"{bond} {c:+.2f}" for bond, c in {**d.breaking, **d.forming}.items())
            print(f"| {name} | {len(S)} | {mu:+.4f} | {d.alignment:.2f} | {d.reacting_share:.0%} | {bonds} "
                  f"| {abs(S[0] @ u):.2f} "                                # S[0] is where it started
                  f"| {to_cm(lowest_mode(x, S, HS, z['masses'])[0]):+.0f} "
                  f"| {published[old]['imag_cm']:+.0f} |")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--measure":
        measure(*sys.argv[2:])
    table()
