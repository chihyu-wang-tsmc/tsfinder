"""P7d: gate G6 for one LOO fold — DFT-refine and certify the fold's NN-pipeline seed.

Usage: python p7d_certify_fold.py <holdout>. cupy process. Same acceptance as P6: refine converges
to n_negative = 1 within <= 10 steps AND lands <= 0.15 A (perm-RMSD) from a certified TS conformer
of the reaction. Cost ledger: scf_solves + Hessians + wall.
"""
import sys, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

HOLD = sys.argv[1]
REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
D = f"{REPO}/docs/results/data"
EV = 27.2114
REFS = {
    "rxn4": [f"{D}/rxn4_ts_rotor.npz", f"{D}/rxn4_ts_s0_corrected.npz"],
    "rxn5": [f"{D}/rxn5_ts_verified.npz", f"{D}/rxn5_ts_s2_corrected.npz"],
    "rxn6": [f"{REPO}/.scratch/rits/audit_rxn_ring6_elim_33_s4.npz"],
}[HOLD]

if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.refine import refine_saddle
    from atomistic_foundation.saddle.verify import classify_stationary_point
    from permrmsd import perm_rmsd

    seed = np.load(f"{OUT}/p7c_{HOLD}_seed.npz", allow_pickle=True)
    x_seed = np.asarray(seed["x_seed"], float)
    syms = tuple(seed["syms"].tolist())
    refs = [np.asarray(np.load(f, allow_pickle=True)["x"], float).reshape(-1) for f in REFS]
    print(f"[{HOLD}] seed RMSD-to-certified {float(seed['d_seed']):.3f} A", flush=True)

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    pes = CachedDFTPES(syms, cfg, be, max_cache=8192)
    r = refine_saddle(pes, x_seed, fmax_tol=0.02, max_steps=20, hessian_recompute=5,
                      use_analytic=True)
    c = classify_stationary_point(pes, r.x, fmax_tol=0.05)
    d = min(perm_rmsd(r.x, xr_, syms, n_restart=8)[0] for xr_ in refs)
    ok = (c.n_negative == 1 and r.steps <= 10 and d < 0.15)
    print(f"[{HOLD}] DFT refine: conv={r.converged} steps={r.steps} exact_H={r.exact_hessians} "
          f"scf={pes.scf_solves}; n_neg={c.n_negative} fmax={c.fmax:.4f}; "
          f"landed RMSD {d:.3f} A", flush=True)
    print(f"[{HOLD}] softest 4: {np.round(np.asarray(c.vib_eigenvalues)[:4], 5)}", flush=True)
    np.savez(f"{OUT}/p7d_{HOLD}_result.npz", x=r.x, e=float(pes.energy(r.x)),
             n_neg=int(c.n_negative), d=d, steps=r.steps, scf=pes.scf_solves)
    print(f"[{HOLD}] GATE G6: {'PASS' if ok else 'FAIL'}  "
          f"({pes.scf_solves} solves + {r.exact_hessians+1} Hessians, {time.time()-t0:.0f}s)",
          flush=True)
