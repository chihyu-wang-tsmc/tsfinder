"""P11c: DFT acceptance of the OMol25 DRIVE-stage seed, to close the end-to-end cost (cupy-only).

Usage: python p11c_certify_drive_seed.py <rxn7|rxn6>

P11 stage 1 produced a seed 0.197 A from the certified TS on the untrained OMol25 surface (the
incumbent trained AIMNet2+Delta surface gave 0.149 A). This certifies it the same way P6 did, so the
end-to-end eSEN number is measured rather than mixed with the incumbent's.
"""
import os
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

CASE = sys.argv[1] if len(sys.argv) > 1 else "rxn7"
REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
D = f"{REPO}/docs/results/data"
EV = 27.2114
CFG = {
    "rxn7": dict(ep=f"{REPO}/.scratch/rxn7v/endpoints.npz",
                 refs=[f"{D}/rxn7v_ts_verified.npz", f"{D}/rxn7v_ts_s0_corrected.npz"]),
    "rxn6": dict(ep=f"{REPO}/.scratch/rxn6/endpoints.npz",
                 refs=[f"{REPO}/.scratch/rits/audit_rxn_ring6_elim_33_s4.npz"]),
}[CASE]
CK = f"{OUT}/p11c_{CASE}.npz"

if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.refine import refine_saddle
    from atomistic_foundation.saddle.verify import classify_stationary_point
    from permrmsd import perm_rmsd

    d = np.load(f"{OUT}/p11_{CASE}_seed.npz", allow_pickle=True)
    x0 = np.asarray(d["x"], float).reshape(-1)
    syms = tuple(d["syms"].tolist())
    ep = np.load(CFG["ep"], allow_pickle=True)
    e_react = float(ep["e_react"])
    refs = [np.asarray(np.load(f, allow_pickle=True)["x"], float).reshape(-1) for f in CFG["refs"]]
    print(f"[{CASE}] OMol25 drive seed, {float(d['d_seed']):.3f} A from the nearest certified TS",
          flush=True)

    pes = CachedDFTPES(syms, MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True,
                                          disp="d3bj"), get_backend("gpu"), max_cache=8192)
    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}
    if "x" in st:
        x, steps = st["x"], int(st["steps"])
    else:
        r = refine_saddle(pes, x0, fmax_tol=0.005, max_steps=12, hessian_recompute=5,
                          use_analytic=True)
        x, steps = r.x, r.steps
        st["x"], st["steps"] = x, steps
        np.savez(CK, **st)
        print(f"[{CASE}] DFT refine: conv={r.converged} steps={steps} fmax={r.fmax:.4f} "
              f"SCF={pes.scf_solves} ({time.time()-t0:.0f}s)", flush=True)
    sp = classify_stationary_point(pes, x, fmax_tol=0.05)
    bar = (float(pes.energy(x)) - e_react) * EV
    dmin = min(perm_rmsd(x, xr, syms, n_restart=8)[0] for xr in refs)
    print(f"[{CASE}] CERTIFY: n_neg={sp.n_negative} barrier {bar:+.3f} eV fmax={sp.fmax:.4f} "
          f"modes {np.round(sp.vib_eigenvalues[:2], 4)}; {dmin:.3f} A from the nearest certified TS",
          flush=True)
    print(f"[{CASE}] drive-stage DFT cost: {pes.scf_solves} SCF, {time.time()-t0:.0f} s", flush=True)
    json.dump(dict(case=CASE, n_neg=int(sp.n_negative), bar=bar, d=float(dmin), steps=int(steps),
                   scf=int(pes.scf_solves), elapsed_s=time.time() - t0),
              open(f"{OUT}/p11c_{CASE}_result.json", "w"), indent=1, default=float)
    print(f"[{CASE}] DONE {time.time()-t0:.0f}s", flush=True)
