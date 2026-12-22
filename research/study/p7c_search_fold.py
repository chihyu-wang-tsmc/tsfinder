"""P7c: the production continuation search on one LOO fold's corrected surface.

Usage: python p7c_search_fold.py <holdout: rxn4|rxn5|rxn6>
Same protocol as P5 (which passed on rxn 7): restrained drive over the reaction's own production
drive coordinate, then Bofill refine on the NN surface. Per the 2026-07-20 methodology, rxn 4 drives
ALL FOUR mapped bonds (its acyclic system fakes progress by compression if only the forming bonds
are restrained); rxns 5/6 drive the two forming bonds. rxn 4 uses the SMILES-rebuilt endpoints
(no IRC descent). The seed is scored against the nearest certified TS conformer — diagnostic only,
nothing about any TS enters the search.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch/study")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

HOLD = sys.argv[1]
REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
EV = 27.2114
D = f"{REPO}/docs/results/data"

CFG = {
    "rxn4": dict(ep=f"{OUT}/rxn4_endpoints_rebuilt.npz",
                 pairs=[(5, 6), (24, 10), (5, 24), (6, 10)],     # form O5-Si6, H24-C10; break O5-H24, Si6-C10
                 refs=[f"{D}/rxn4_ts_rotor.npz", f"{D}/rxn4_ts_s0_corrected.npz"]),
    "rxn5": dict(ep=f"{REPO}/.scratch/rxn5/endpoints.npz",
                 pairs=[(9, 6), (1, 14)],                         # forming only, ring free
                 refs=[f"{D}/rxn5_ts_verified.npz", f"{D}/rxn5_ts_s2_corrected.npz"]),
    "rxn6": dict(ep=f"{REPO}/.scratch/rxn6/endpoints.npz",
                 pairs=[(5, 6), (27, 17)],                        # forming only
                 refs=[f"{REPO}/.scratch/rits/audit_rxn_ring6_elim_33_s4.npz"]),
}[HOLD]
K, N = 8.0, 13
CK = f"{OUT}/p7c_{HOLD}.npz"

from p5_drive_nn import Restrained     # the verbatim production restraint wrapper

if __name__ == "__main__":
    t0 = time.time()
    import torch
    from p4a_eval import CorrectedPES
    from aimnet2calc import AIMNet2Calculator
    from atomistic_foundation.model.pes_model import PESModel
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import refine_saddle
    from permrmsd import perm_rmsd

    res = json.load(open(f"{OUT}/p7_{HOLD}_result.json"))
    SCALE = float(res["scale"])
    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PESModel(hidden_scalars=32).to(DEV)
    model.load_state_dict(torch.load(f"{OUT}/delta_fold_{HOLD}.pt", map_location=DEV))
    model.eval()
    calc = AIMNet2Calculator("aimnet2")

    ep = np.load(CFG["ep"], allow_pickle=True)
    syms = tuple(ep["syms"].tolist())
    x_r = np.asarray(ep["x_react"], float).reshape(-1)
    x_p = np.asarray(ep["x_prod"], float).reshape(-1)
    refs = [np.asarray(np.load(f, allow_pickle=True)["x"], float).reshape(-1) for f in CFG["refs"]]
    pes = CorrectedPES(calc, model, syms, DEV, scale=SCALE)
    e_r = pes.energy(x_r)
    print(f"[{HOLD}] LOO fold surface (val fRMSE {res['val_force_rmse']:.5f}, "
          f"zero {res['zero_rmse']:.5f}); drive pairs {CFG['pairs']}", flush=True)

    p0, pp = x_r.reshape(-1, 3), x_p.reshape(-1, 3)
    PAIRS = CFG["pairs"]
    START = [float(np.linalg.norm(p0[a-1] - p0[b-1])) for a, b in PAIRS]
    END = [float(np.linalg.norm(pp[a-1] - pp[b-1])) for a, b in PAIRS]
    rep = lambda x: {f"{a}-{b}": round(float(np.linalg.norm(
        x.reshape(-1, 3)[a-1] - x.reshape(-1, 3)[b-1])), 3) for a, b in PAIRS}
    print(f"[{HOLD}] drive: " + ", ".join(f"{a}-{b} {s:.2f}->{e:.2f}"
                                          for (a, b), s, e in zip(PAIRS, START, END)), flush=True)

    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}
    x = x_r.copy()
    es = []
    for n in range(N):
        f = n / (N - 1)
        tgt = [a + f * (b - a) for a, b in zip(START, END)]
        if f"x_{n}" in st:
            x = st[f"x_{n}"]
            es.append(float(st[f"e_{n}"]))
            continue
        r = fire_minimize(Restrained(pes, PAIRS, tgt, K), x, fmax_tol=0.01, max_iter=300)
        x = r.x
        e = pes.energy(x)
        es.append(e)
        st[f"x_{n}"], st[f"e_{n}"] = x, e
        np.savez(CK, **st)
        print(f"[{HOLD} {n:2d}] dE={(e-e_r)*EV:+.3f} eV  {rep(x)}  it={r.iterations}", flush=True)

    es = np.array(es)
    top = int(np.argmax(es))
    d_top = min(perm_rmsd(st[f"x_{top}"], xr_, syms, n_restart=8)[0] for xr_ in refs)
    print(f"[{HOLD}] drive top: pt {top}, dE={(es[top]-e_r)*EV:+.3f} eV; "
          f"nearest-certified-TS RMSD {d_top:.3f} A", flush=True)

    if "x_seed" in st:
        x_seed = st["x_seed"]
    else:
        r = refine_saddle(pes, st[f"x_{top}"], fmax_tol=0.01, max_steps=40, hessian_recompute=5,
                          use_analytic=False)
        x_seed = r.x
        st["x_seed"] = x_seed
        np.savez(CK, **st)
        print(f"[{HOLD}] NN refine: conv={r.converged} steps={r.steps} fmax={r.fmax:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    d_seed = min(perm_rmsd(x_seed, xr_, syms, n_restart=8)[0] for xr_ in refs)
    bar = (pes.energy(x_seed) - e_r) * EV
    np.savez(f"{OUT}/p7c_{HOLD}_seed.npz", x_seed=x_seed, syms=np.array(syms), d_seed=d_seed,
             e_react_dft=float(ep["e_react"]) if "e_react" in ep.files else np.nan)
    print(f"[{HOLD}] SEED nearest-certified RMSD = {d_seed:.3f} A; NN barrier {bar:+.2f} eV", flush=True)
    print(f"[{HOLD}] GATE G5' (<=0.5 A): {'PASS' if d_seed <= 0.5 else 'FAIL'}  "
          f"DONE {time.time()-t0:.0f}s", flush=True)
