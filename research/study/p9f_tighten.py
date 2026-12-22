"""P9f: is the residual barrier gap a convergence-tolerance artefact? (cupy-only)

Usage: python p9f_tighten.py <rxn6|rxn7>

P9b accepted at fmax_tol = 0.02 -- the tolerance P5/P6 used for the drive-stage acceptance. The
classical ensemble stage refined to 0.005. For rxn 6 that left the certified landing at fmax 0.0121,
0.118 A from the classical champion and +0.094 eV above it. Prediction under test: continuing the
SAME refinement to the classical stage's 0.005 closes the gap, i.e. the difference is tolerance, not
a different stationary point. Reported either way.
"""
import os
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

CASE = sys.argv[1]
REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
RITS = f"{REPO}/.scratch/rits"
EV = 27.2114

CFG = {
    "rxn7": dict(ep=f"{REPO}/.scratch/rxn7v/endpoints.npz", key="rxn_ring_open_33"),
    "rxn6": dict(ep=f"{REPO}/.scratch/rxn6/endpoints.npz", key="rxn_ring6_elim_33"),
}[CASE]
CK = f"{OUT}/p9f_{CASE}.npz"

if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.refine import refine_saddle
    from atomistic_foundation.saddle.verify import classify_stationary_point
    from permrmsd import perm_rmsd

    prev = json.load(open(f"{OUT}/p9b_{CASE}_result.json"))
    seeds = dict(np.load(f"{OUT}/p9b_{CASE}.npz", allow_pickle=True))
    ep = np.load(CFG["ep"], allow_pickle=True)
    syms = tuple(ep["syms"].tolist())
    e_react = float(ep["e_react"])
    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}

    for r in prev["results"]:
        si = int(r["s"])
        tag = f"s{si}"
        ref_file = f"{RITS}/audit_{CFG['key']}_{tag}.npz"
        d = np.load(ref_file, allow_pickle=True)
        x_ref = np.asarray(d["x"], float).reshape(-1)
        bar_ref = float(d["bar"])
        print(f"\n[{tag}] P9b landing: {r['bar']:+.3f} eV n_neg={r['n_neg']}, "
              f"{r['d_own']:.3f} A from the classical landing ({bar_ref:+.3f} eV). "
              f"Continuing to fmax 0.005.", flush=True)
        pes = CachedDFTPES(syms, cfg := MethodConfig(functional="b3lyp", basis="def2-tzvp",
                                                    df=True, disp="d3bj"),
                           get_backend("gpu"), max_cache=8192)
        if f"x_{tag}" in st:
            x, steps = st[f"x_{tag}"], int(st[f"steps_{tag}"])
            print(f"[{tag}] checkpoint ({steps} steps)", flush=True)
        else:
            rr = refine_saddle(pes, seeds[f"x_{tag}"], fmax_tol=0.005, max_steps=12,
                               hessian_recompute=5, use_analytic=True)
            x, steps = rr.x, rr.steps
            st[f"x_{tag}"], st[f"steps_{tag}"] = x, steps
            np.savez(CK, **st)
            print(f"[{tag}] tight refine: conv={rr.converged} steps={steps} fmax={rr.fmax:.4f} "
                  f"SCF={pes.scf_solves} ({time.time()-t0:.0f}s)", flush=True)
        sp = classify_stationary_point(pes, x, fmax_tol=0.05)
        bar = (float(pes.energy(x)) - e_react) * EV
        dref = perm_rmsd(x, x_ref, syms, n_restart=8)[0]
        print(f"[{tag}] TIGHT: n_neg={sp.n_negative} bar={bar:+.3f} eV (classical {bar_ref:+.3f}, "
              f"gap {bar-bar_ref:+.3f}) fmax={sp.fmax:.4f} RMSD to classical landing {dref:.3f} A "
              f"| SCF={pes.scf_solves} ({time.time()-t0:.0f}s)", flush=True)
        st[f"res_{tag}"] = json.dumps(dict(s=si, n_neg=int(sp.n_negative), bar=bar, d=float(dref),
                                           steps=steps, scf=int(pes.scf_solves),
                                           bar_ref=bar_ref, was=r["bar"]))
        np.savez(CK, **st)
        del pes

    json.dump({k: json.loads(str(v)) for k, v in st.items() if k.startswith("res_")},
              open(f"{OUT}/p9f_{CASE}_result.json", "w"), indent=1, default=float)
    print(f"\n[{CASE}] DONE {time.time()-t0:.0f}s", flush=True)
