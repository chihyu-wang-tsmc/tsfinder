"""P18: can one number tell the reaction mode from everything else a molecule can do? (CPU only)

The threshold in tsfind/modes.py rests on this script and on the archive it writes,
docs/results/data/mode_direction_survey.npz. At each geometry it takes a GFN2-xTB Hessian and
describes the strongest mode, which at a transition state should be the reaction, and every OTHER
soft mode (eigenvalue < 0.02 Ha/A^2), the kind that turns up as a spurious second negative mode.
A useful measure separates the two groups.

* own: the 14 transition-state geometries archived in this repository (5 reactions), plus two that
  are index-1 or worse and are NOT transition states of the reaction;
* independent: 400 published transition states from Reaction-QM (B3LYP-D3 geometries), 200 drawn at
  random and 200 more drawn from those containing silicon.

GFN2-xTB, not DFT: what is borrowed from it is the direction of a mode, never a count.

    python research/study/p18_mode_direction.py                          # tables from the archive
    python research/study/p18_mode_direction.py --measure B3LYPD3_TZVP.h5   # redo it, ~5 min, 4 cores

Measuring needs rdkit, tblite, ase and h5py on top of the core dependencies.
"""
from __future__ import annotations

import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")            # one geometry per core

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
ARCHIVE = REPO / "docs/results/data/mode_direction_survey.npz"

DATA, VENDOR, RUN = "docs/results/data", "deliverable/vendor-level-wb97x", "runs/rxn7_dehydro_54"
OWN = [                                                   # file names keep the pre-2026-09 numbering
    ("rxn1_acyclic_26", f"{DATA}/rxn4_ts_rotor.npz"),
    ("rxn1_acyclic_26", f"{DATA}/rxn4_ts_s0_corrected.npz"),
    ("rxn1_acyclic_26", f"{VENDOR}/rxn4_ts_s0.xyz"),
    ("rxn2_ring4_open_27", f"{DATA}/rxn5_ts_verified.npz"),
    ("rxn2_ring4_open_27", f"{DATA}/rxn5_ts_s2_corrected.npz"),
    ("rxn2_ring4_open_27", f"{VENDOR}/rxn5_ts_s2.xyz"),
    ("rxn3_ring6_elim_33", f"{DATA}/rxn6_ts_candidate.npz"),
    ("rxn3_ring6_elim_33", f"{DATA}/rxn6_ts_s4_certified.npz"),
    ("rxn3_ring6_elim_33", f"{VENDOR}/rxn6_ts_s4.xyz"),
    ("rxn4_ring6_open_33", f"{DATA}/rxn7v_ts_verified.npz"),
    ("rxn4_ring6_open_33", f"{DATA}/rxn7v_ts_s0_corrected.npz"),
    ("rxn4_ring6_open_33", f"{VENDOR}/rxn7_ts_s0.xyz"),
    ("rxn7_dehydro_54", f"{RUN}/certified_s4.xyz"),
    ("rxn7_dehydro_54", f"{DATA}/rxn7_dehydro_54_ts_certified.npz"),
]
NOT_TS = [
    ("rxn7_dehydro_54", f"{RUN}/certified_s2.xyz"),                         # index 4 on DFT
    ("rxn7_dehydro_54", f"{DATA}/rxn7_dehydro_54_methyl_rotor_gfn2.npz"),   # a methyl on its barrier
]
SOFT = 0.02
N_DRAWN = 200


def own_jobs():
    from tsfind import reactions as R
    from tsfind.geometry import read_xyz

    for source, cases in (("own", OWN), ("not a TS", NOT_TS)):
        for name, path in cases:
            x = (read_xyz(REPO / path)[1] if path.endswith(".xyz") else
                 np.load(REPO / path, allow_pickle=True)["x"])
            yield source, f"{name} {Path(path).stem}", R.load(name).smiles, np.asarray(x, float)


def independent_jobs(h5_path):
    """Closed-shell neutral reactions, drawn by id so that the draw is reproducible."""
    import h5py

    rng, drawn = random.Random(7), set()
    with h5py.File(h5_path, "r") as h5:
        blocks = {tuple(map(int, b.split("_")[-2:])): b for b in h5}     # (first id, last id)
        for silicon_only in (False, True):
            wanted = len(drawn) + N_DRAWN
            while len(drawn) < wanted:
                span = rng.choice(sorted(blocks))
                rid = f"RXN_{rng.randint(*span):010d}"
                if rid in drawn or rid not in h5[blocks[span]]:
                    continue
                ts = h5[blocks[span]][rid]["TS"]
                if ts["charge"][()] != 0 or ts["multiplicity"][()] != 1:
                    continue
                if silicon_only and 14 not in ts["atomic_numbers"][()]:
                    continue
                drawn.add(rid)
                yield "Reaction-QM", rid, ts["smiles"][()].decode(), ts["coordinates"][()]


def measure(job):
    """Rows (source, name, rank, eigenvalue, alignment, share, mass-weighted alignment)."""
    from ase.data import atomic_masses, atomic_numbers

    from atomistic_foundation.saddle.verify import _fd_hessian, _trans_rot_basis
    from tsfind.modes import describe_mode
    from tsfind.reactions import reaction_from_smiles
    from tsfind.surfaces import make_surface

    source, name, smiles, x = job
    x = np.asarray(x, float).reshape(-1)
    try:
        rx = reaction_from_smiles(name, smiles)
    except ValueError:                                    # a pure bond cleavage: no forming bond
        return []
    H = _fd_hessian(make_surface("gfn2", rx.symbols), x, 0.01)

    def spectrum(scale):
        """Modes of H in coordinates divided by `scale`, handed back as Cartesian displacements."""
        B = _trans_rot_basis(x) / scale[:, None]
        Q = np.linalg.svd(B, full_matrices=True)[0][:, B.shape[1]:]
        lam, V = np.linalg.eigh(Q.T @ (H * np.outer(scale, scale)) @ Q)
        return lam, (Q @ V) * scale[:, None]

    masses = np.repeat([atomic_masses[atomic_numbers[s]] for s in rx.symbols], 3)
    lam, V = spectrum(np.ones(len(x)))
    lam_mw, V_mw = spectrum(1.0 / np.sqrt(masses))
    rows = []
    for k in range(len(lam)):
        if k == 0 or lam[k] < SOFT:
            d = describe_mode(rx, x, V[:, k], lam[k])
            rows.append((source, name, k, d.eigenvalue, d.alignment, d.reacting_share,
                         describe_mode(rx, x, V_mw[:, k], lam_mw[k]).alignment))
    return rows


def tables() -> None:
    a = np.load(ARCHIVE, allow_pickle=True)
    source, name, rank = a["source"], a["name"], a["rank"]
    print("| geometry | strongest mode | alignment | share | next best alignment | next best share |")
    print("|---|---|---|---|---|---|")
    for n in dict.fromkeys(name[source != "Reaction-QM"]):
        i, others = np.flatnonzero((name == n) & (rank == 0))[0], (name == n) & (rank > 0)
        print(f"| {n} | {a['eigenvalue'][i]:+.4f} | {a['alignment'][i]:.2f} | {a['share'][i]:.0%} | "
              f"{a['alignment'][others].max():.2f} | {a['share'][others].max():.0%} |")

    ours, theirs = source == "own", source == "Reaction-QM"
    # On GFN2-xTB a few B3LYP geometries have no negative mode at all, hence no reaction mode to read.
    first = theirs & (rank == 0) & (a["eigenvalue"] < -1e-3)
    rest = theirs & (rank > 0)
    print(f"\nown: {np.sum(ours & (rank == 0))} transition states, {np.sum(ours & (rank > 0))} other "
          f"soft modes, highest alignment among those {a['alignment'][ours & (rank > 0)].max():.2f}")
    print(f"Reaction-QM: {np.sum(theirs & (rank == 0))} transition states, {first.sum()} with a "
          f"negative strongest mode, {rest.sum()} other soft modes\n")
    print("| criterion | reaction modes missed | other soft modes let through | sum |")
    print("|---|---|---|---|")

    def errors(key, t):
        return np.mean(a[key][first] < t), np.mean(a[key][rest] >= t)

    grid = np.linspace(0.05, 0.95, 91)
    for key, label, ts in (("alignment", "alignment", (0.15, 0.20, 0.25, 0.30, 0.35)),
                           ("share", "share of the motion", (0.10,)),
                           ("alignment_mw", "mass-weighted alignment", ())):
        best = min(grid, key=lambda t: sum(errors(key, t)))
        for t, mark in [(t, "") for t in ts] + [(best, " (its best)")]:
            missed, through = errors(key, t)
            print(f"| {label} ≥ {t:.2f}{mark} | {missed:.1%} | {through:.1%} | {missed + through:.1%} |")


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--measure":
        jobs = [*own_jobs(), *independent_jobs(sys.argv[2])]
        with ProcessPoolExecutor() as pool:
            rows = [row for found in pool.map(measure, jobs, chunksize=2) for row in found]
        keys = ("source", "name", "rank", "eigenvalue", "alignment", "share", "alignment_mw")
        np.savez_compressed(
            ARCHIVE, **{k: np.array(column) for k, column in zip(keys, zip(*rows))},
            note="One row per soft mode: GFN2-xTB Hessians at stored transition states, described by "
                 "tsfind.modes. rank 0 is the strongest mode. Written by "
                 "research/study/p18_mode_direction.py for docs/results/2026-12-23-mode-direction-check.md; "
                 "holds no geometries.")
    tables()


if __name__ == "__main__":
    main()
