"""P6 / gate G6: DFT-refine and certify the pipeline-on-NN seed for rxn 7, counting every solve.

The seed (p5_seed.npz) came from the production search protocol run entirely on the corrected NN
surface: restrained drive over the mapped forming bonds + Bofill refine, 49 s wall, zero DFT,
landing 0.149 A from the true certified TS (which the search never saw). This script asks the only
question left: does DFT accept it, and at what cost?

  G6 PASS = refine converges to n_neg = 1 within <= 10 refine steps, and the landed saddle is the
  true TS (perm-RMSD < 0.15 A). Cost ledger: scf_solves + exact Hessians + wall time, against the
  classical all-DFT pipeline for this same reaction (~6.4 GPU-h: endpoints/drive/refine/certify).

cupy process, no torch (CUDA-lib conflict measured earlier).
"""
import sys, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
EV = 27.2114

if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.refine import refine_saddle
    from atomistic_foundation.saddle.verify import classify_stationary_point
    from permrmsd import perm_rmsd

    seed = np.load(f"{OUT}/p5_seed.npz", allow_pickle=True)
    x_seed = np.asarray(seed["x_seed"], float)
    syms = tuple(seed["syms"].tolist())
    ts = np.load(f"{REPO}/docs/results/data/rxn7v_ts_verified.npz", allow_pickle=True)
    x_true = np.asarray(ts["x"], float).reshape(-1)
    ep = np.load(f"{REPO}/.scratch/rxn7v/endpoints.npz", allow_pickle=True)
    e_react = float(ep["e_react"])
    print(f"rxn 7 seed from the NN pipeline: perm-RMSD {float(seed['d_seed']):.3f} A from true TS "
          f"(search cost: 49 s NN, zero DFT)", flush=True)

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    pes = CachedDFTPES(syms, cfg, be, max_cache=8192)

    r = refine_saddle(pes, x_seed, fmax_tol=0.02, max_steps=20, hessian_recompute=5,
                      use_analytic=True)
    n_ref = pes.scf_solves
    print(f"DFT refine: converged={r.converged} steps={r.steps} exact_H={r.exact_hessians} "
          f"scf_solves={n_ref} hessian_source={r.hessian_source} ({time.time()-t0:.0f}s)", flush=True)

    c = classify_stationary_point(pes, r.x, fmax_tol=0.05)
    d = perm_rmsd(r.x, x_true, syms, n_restart=8)[0]
    bar_cx = (float(pes.energy(r.x)) - e_react) * EV
    print(f"certification: n_negative={c.n_negative} fmax={c.fmax:.4f} source={c.hessian_source}",
          flush=True)
    print(f"softest 4: {np.round(np.asarray(c.vib_eigenvalues)[:4], 5)}", flush=True)
    print(f"landed saddle: perm-RMSD to true TS = {d:.3f} A; barrier vs stored complex zero = "
          f"{bar_cx:+.3f} eV (audited: +1.291)", flush=True)

    ok = (c.n_negative == 1 and r.steps <= 10 and d < 0.15)
    np.savez(f"{OUT}/p6_result.npz", x=r.x, e=float(pes.energy(r.x)), n_neg=int(c.n_negative),
             vib=np.asarray(c.vib_eigenvalues), d_true=d, steps=r.steps, scf=pes.scf_solves)
    print(f"\nGATE G6 (n_neg=1, <=10 steps, lands on true TS): {'PASS' if ok else 'FAIL'}", flush=True)
    print(f"total DFT cost of the ML-seeded arm: {pes.scf_solves} gradient solves + "
          f"{r.exact_hessians + 1} analytic Hessians, {time.time()-t0:.0f}s wall "
          f"(classical all-DFT pipeline for rxn 7: ~6.4 GPU-h)", flush=True)
    print(f"DONE {time.time()-t0:.0f}s", flush=True)
