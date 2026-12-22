"""Reaction 6: the reactant complex failed acceptance at +0.076 eV. Diagnose before touching the
threshold.

Two hypotheses, and they call for different actions:
 (a) PLACEMENT ARTEFACT. The placer optimises a GEOMETRIC objective, not energy, so it can return a
     tidy-looking but energetically poor arrangement. Reaction 6 is the first case where the two
     forming contacts involve mutually BONDED atoms on both sides (O5-H27 are 0.96 A apart; Si6-Cl17
     are ~2.05 A apart), so pinning both contacts at 3.60 A may be over-constrained and strain the
     complex. -> different seeds / contact distances should find a bound arrangement.
 (b) GENUINELY (NEARLY) UNBOUND. Not every pair forms a bound vdW complex. If every placement lands
     at or above zero, the honest reading is that this reactant complex does not exist as a minimum,
     and the barrier must be referenced to the SEPARATED fragments instead.

Either way the answer comes from measurement, not from widening the acceptance window. Reactions 4
and 5 both landed at -0.165 / -0.226 eV, so a bound arrangement, if it exists, should be findable.
"""
import os
import time
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from rdkit import Chem
from rdkit.Chem import AllChem
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.saddle.dft_pes import CachedDFTPES
from atomistic_foundation.saddle.minimize import fire_minimize

if __name__ == "__main__":
    SCR = "/home/mcc/tsml-tsmc/.scratch/rxn6"
    EV = 27.2114
    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    t0 = time.time()
    VDW = {"H": 1.10, "C": 1.70, "O": 1.52, "Si": 2.10, "Cl": 1.75}

    SILANOL = "[C:1]([Si:2]([C:3]([H:21])([H:22])[H:23])([C:4]([H:24])([H:25])[H:26])[O:5][H:27])([H:18])([H:19])[H:20]"
    RING = "[Si:6]1([Cl:7])([Cl:17])[C:8]([H:28])([H:29])[Si:9]([Cl:10])([Cl:11])[C:12]([H:30])([H:31])[Si:13]([Cl:14])([Cl:15])[C:16]1([H:32])[H:33]"

    def meta(smi):
        m = Chem.MolFromSmiles(smi, sanitize=False); Chem.SanitizeMol(m)
        d = {a.GetAtomMapNum(): a.GetSymbol() for a in m.GetAtoms()}
        maps = sorted(d)
        return maps, tuple(d[k] for k in maps)

    F = dict(np.load(f"{SCR}/frags.npz", allow_pickle=True))
    frag = {}
    for name, smi in (("silanol", SILANOL), ("ring", RING)):
        maps, syms = meta(smi)
        x = F[f"x_{name}"].reshape(-1, 3)
        frag[name] = dict(maps=maps, syms=syms, energy=float(F[f"e_{name}"]),
                          pos={k: x[i] for i, k in enumerate(maps)})
    sil, ring = frag["silanol"], frag["ring"]
    e_sep = sil["energy"] + ring["energy"]
    print(f"separated fragments E = {e_sep:.6f}", flush=True)

    def place(contacts, d0, seed):
        posA = np.array([sil["pos"][k] for k in sil["maps"]])
        posB0 = np.array([ring["pos"][k] for k in ring["maps"]]); posB0 -= posB0.mean(axis=0)
        iA = [sil["maps"].index(a) for a, _ in contacts]
        iB = [ring["maps"].index(b) for _, b in contacts]
        rmin = 0.85 * (np.array([VDW[s] for s in sil["syms"]])[:, None]
                       + np.array([VDW[s] for s in ring["syms"]])[None, :])
        ctr = posA[iA].mean(axis=0)
        v = ctr - posA.mean(axis=0); n = np.linalg.norm(v)
        aim = ctr + 3.0 * (v / n if n > 1e-8 else np.array([0., 0., 1.]))
        rng = np.random.default_rng(seed)

        def unpack(p):
            return posB0 @ Rotation.from_rotvec(p[3:]).as_matrix().T + p[:3]

        def obj(p):
            pB = unpack(p)
            d = np.linalg.norm(posA[:, None, :] - pB[None, :, :], axis=-1)
            e = 10.0 * np.sum((d[iA, iB] - d0) ** 2)
            viol = np.maximum(0.0, rmin - d); viol[iA, iB] = 0.0
            return e + 5.0 * np.sum(viol ** 2)

        best = None
        for _ in range(64):
            p0 = np.concatenate([aim + rng.normal(0, 0.8, 3), rng.normal(0, 2.0, 3)])
            r = minimize(obj, p0, method="L-BFGS-B")
            if best is None or r.fun < best[0]:
                best = (r.fun, unpack(r.x))
        return best[1]

    # (a) both contacts pinned, varied distance/seed;  (b) ONLY the primary O5->Si6 attack pinned
    TRIALS = [
        ("both @3.6 seed11 (original)", [(5, 6), (27, 17)], 3.60, 11),
        ("both @4.0 seed3",             [(5, 6), (27, 17)], 4.00, 3),
        ("O5-Si6 only @3.4 seed5",      [(5, 6)],           3.40, 5),
        ("H27-Cl17 only @2.8 seed7",    [(27, 17)],         2.80, 7),
    ]
    CK = f"{SCR}/place_diag.npz"
    saved = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}
    results = []
    for i, (label, contacts, d0, seed) in enumerate(TRIALS):
        key = f"x_{i}"
        if key in saved:
            bind = float(saved[f"b_{i}"])
            print(f"[{i}] {label:32s} BINDING {bind:+.3f} eV (checkpoint)", flush=True)
            results.append((bind, label, saved[key]))
            continue
        posB = place(contacts, d0, seed)
        allpos = dict(sil["pos"]); allpos.update({k: posB[j] for j, k in enumerate(ring["maps"])})
        maps = sorted(allpos)
        sym_of = dict(zip(sil["maps"], sil["syms"])) | dict(zip(ring["maps"], ring["syms"]))
        syms = tuple(sym_of[k] for k in maps)
        x0 = np.array([allpos[k] for k in maps]).reshape(-1)
        pes = CachedDFTPES(syms, cfg, be, max_cache=4096)
        r = fire_minimize(pes, x0, fmax_tol=0.005, max_iter=300)
        bind = (r.energy - e_sep) * EV
        saved[key] = r.x; saved[f"b_{i}"] = bind; saved["syms"] = np.array(syms)
        np.savez(CK, **saved)
        p = r.x.reshape(-1, 3)
        dd = {f"{a}-{b}": round(float(np.linalg.norm(p[a-1]-p[b-1])), 2)
              for a, b in [(5, 6), (27, 17), (5, 27), (6, 17)]}
        print(f"[{i}] {label:32s} BINDING {bind:+.3f} eV  it={r.iterations} {dd} "
              f"({time.time()-t0:.0f}s)", flush=True)
        results.append((bind, label, r.x))

    results.sort(key=lambda t: t[0])
    best_bind, best_label, best_x = results[0]
    print(f"\nbest: {best_label} at {best_bind:+.3f} eV", flush=True)
    if -0.6 < best_bind < 0.05:
        np.savez(f"{SCR}/react_fixed.npz", x=best_x, bind=best_bind, syms=saved["syms"],
                 e_sep=e_sep)
        print("PLACEMENT ARTEFACT confirmed -> bound arrangement found, acceptance now passes.",
              flush=True)
    else:
        print("Every placement is at/above zero -> this reactant complex is NOT a bound minimum. "
              "Reference the barrier to the SEPARATED fragments instead of widening the window.",
              flush=True)
    print(f"TOTAL {time.time()-t0:.0f}s", flush=True)
