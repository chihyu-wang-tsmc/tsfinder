"""P11b: DFT acceptance of the champion the OMol25 ensemble stage picked (cupy-only).

Usage: python p11b_certify_esen.py <rxn7|rxn6>

P11 (zero DFT, 196 s, untrained surface) ranked rxn 7's five conformers with a maximum barrier error
of 0.055 eV and picked the DFT champion s0 -- the ranking the incumbent AIMNet2+Delta surface got
wrong. If that ranking is trustworthy, the ensemble stage certifies ONE geometry instead of five.
This is the test of that: refine the champion to the classical stage's own tolerance (0.005) and
certify. Success = n_neg 1, barrier within 0.05 eV of the classical champion, converged in <= 3
steps from a landing already 0.042 A away.
"""
import os
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch/study")

CASE = sys.argv[1] if len(sys.argv) > 1 else "rxn7"
REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
RITS = f"{REPO}/.scratch/rits"
EV = 27.2114

CFG = {
    "rxn7": dict(ep=f"{REPO}/.scratch/rxn7v/endpoints.npz", key="rxn_ring_open_33",
                 pairs=[(13, 18), (1, 10), (13, 10), (1, 18)], champ_bar=1.291),
    "rxn6": dict(ep=f"{REPO}/.scratch/rxn6/endpoints.npz", key="rxn_ring6_elim_33",
                 pairs=[(5, 27), (6, 17), (5, 6), (27, 17)], champ_bar=0.892),
}[CASE]
CK = f"{OUT}/p11b_{CASE}.npz"

if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.refine import refine_saddle
    from atomistic_foundation.saddle.verify import classify_stationary_point
    from permrmsd import perm_rmsd

    res = json.load(open(f"{OUT}/p11_{CASE}_result.json"))
    si = int(res["champion"])
    seeds = dict(np.load(f"{OUT}/p11_{CASE}.npz", allow_pickle=True))
    x0 = seeds[f"ens_s{si}"]
    ep = np.load(CFG["ep"], allow_pickle=True)
    syms = tuple(ep["syms"].tolist())
    e_react = float(ep["e_react"])
    ref = np.load(f"{RITS}/audit_{CFG['key']}_s{si}.npz", allow_pickle=True)
    x_ref = np.asarray(ref["x"], float).reshape(-1)

    print(f"[{CASE}] OMol25 ensemble champion = s{si}; NN barrier "
          f"{[r for r in res['rows'] if r['s']==si][0]['bar']:+.3f} eV; landing "
          f"{[r for r in res['rows'] if r['s']==si][0]['d_own']:.3f} A from its certified "
          f"counterpart. ONE geometry goes to DFT.", flush=True)

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    pes = CachedDFTPES(syms, cfg, get_backend("gpu"), max_cache=8192)
    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}
    if "x" in st:
        x, steps = st["x"], int(st["steps"])
        print(f"[{CASE}] checkpoint ({steps} steps)", flush=True)
    else:
        r = refine_saddle(pes, x0, fmax_tol=0.005, max_steps=12, hessian_recompute=5,
                          use_analytic=True)
        x, steps = r.x, r.steps
        st["x"], st["steps"] = x, steps
        np.savez(CK, **st)
        print(f"[{CASE}] DFT refine: conv={r.converged} steps={steps} fmax={r.fmax:.4f} "
              f"exact_H={r.exact_hessians} SCF={pes.scf_solves} ({time.time()-t0:.0f}s)", flush=True)

    sp = classify_stationary_point(pes, x, fmax_tol=0.05)
    bar = (float(pes.energy(x)) - e_react) * EV
    d = perm_rmsd(x, x_ref, syms, n_restart=8)[0]
    p = x.reshape(-1, 3)
    fp = [round(float(np.linalg.norm(p[a - 1] - p[b - 1])), 3) for a, b in CFG["pairs"]]
    print(f"\n[{CASE}] CERTIFY: n_neg={sp.n_negative} barrier {bar:+.3f} eV "
          f"(classical champion {CFG['champ_bar']:+.3f}, gap {bar-CFG['champ_bar']:+.3f}) "
          f"fmax={sp.fmax:.4f} modes {np.round(sp.vib_eigenvalues[:2], 4)}", flush=True)
    print(f"[{CASE}] {d:.3f} A from the classical certified champion; fingerprint {fp}", flush=True)
    print(f"[{CASE}] DFT cost: {pes.scf_solves} SCF solves, {time.time()-t0:.0f} s "
          f"-- for the WHOLE ensemble stage", flush=True)
    json.dump(dict(case=CASE, s=si, n_neg=int(sp.n_negative), bar=bar, d=float(d), steps=int(steps),
                   scf=int(pes.scf_solves), elapsed_s=time.time() - t0),
              open(f"{OUT}/p11b_{CASE}_result.json", "w"), indent=1, default=float)
    np.savez(f"{OUT}/p11b_{CASE}_result.npz", x=x, syms=np.array(syms), bar=bar,
             n_neg=int(sp.n_negative), vib=sp.vib_eigenvalues)
    print(f"[{CASE}] DONE {time.time()-t0:.0f}s", flush=True)
