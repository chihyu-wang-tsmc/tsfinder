"""P8: IRC adjudication of the rxn5-fold saddle — new TS conformer, or a different saddle?

The LOO rxn5 fold's DFT-accepted saddle is clean n_neg=1 but sits 0.532 A from both stored certified
conformers, with a stiffer reaction mode (-0.488 vs -0.146/-0.124). Two hypotheses, and only
connectivity separates them: (a) a NEW conformer of the true ring-opening TS -> forward IRC forms
O9-Si6 + C1-H14 and reverse keeps the reactant bonding; (b) some other saddle -> it doesn't.
Evaluated on RELAXED landings (the audit's rule). Displace +-0.35 A along the analytic reaction
mode, relax free at fmax 0.006, read the four mapped distances.
"""
import sys, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
EV = 27.2114
PAIRS = [(9, 14), (1, 6), (9, 6), (1, 14)]     # break O9-H14, C1-Si6; form O9-Si6, C1-H14
REACT = [0.963, 1.876, 3.830, 4.117]
PROD = [5.908, 4.794, 1.603, 1.088]

def fp(x):
    p = np.asarray(x, float).reshape(-1, 3)
    return [round(float(np.linalg.norm(p[a-1] - p[b-1])), 3) for a, b in PAIRS]

if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import _projected_modes

    d = np.load(f"{OUT}/p7d_rxn5_result.npz", allow_pickle=True)
    x = np.asarray(d["x"], float)
    ep = np.load(f"{REPO}/.scratch/rxn5/endpoints.npz", allow_pickle=True)
    syms = tuple(ep["syms"].tolist())
    e_react = float(ep["e_react"])
    print(f"rxn5-fold saddle: n_neg={int(d['n_neg'])}, barrier vs zero "
          f"{(float(d['e'])-e_react)*EV:+.3f} eV, fingerprint {fp(x)}", flush=True)

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    pes = CachedDFTPES(syms, cfg, be, max_cache=8192)
    H = np.asarray(pes.hessian(x))
    lam, V, Q = _projected_modes(H, x)
    v = Q @ V[:, 0]
    v /= np.linalg.norm(v)
    print(f"reaction mode {lam[0]:+.4f} ({time.time()-t0:.0f}s)", flush=True)

    for sgn, name in ((+1.0, "dir+"), (-1.0, "dir-")):
        r = fire_minimize(pes, x + sgn * 0.35 * v, fmax_tol=0.006, max_iter=600)
        f = fp(r.x)
        dE = (r.energy - e_react) * EV
        made = f[2] < 2.2 and f[3] < 1.6            # forming bonds made -> product side
        intact = f[0] < 1.2 and f[1] < 2.2          # breaking bonds intact -> reactant side
        side = "PRODUCT side" if made else ("REACTANT side" if intact else "NEITHER")
        print(f"[{name}] dE={dE:+.3f} eV fmax->{r.fmax:.4f} conv={r.converged} it={r.iterations} "
              f"{dict(zip(['O9-H14','C1-Si6','O9-Si6','C1-H14'], f))} -> {side} "
              f"({time.time()-t0:.0f}s)", flush=True)

    print("\nVERDICT: if one side is PRODUCT and the other REACTANT, this saddle CONNECTS the "
          "reaction -> a new certified TS conformer found by the LOO fold. Otherwise it is a "
          "different saddle and the fold row stays FAIL.", flush=True)
    print(f"DONE {time.time()-t0:.0f}s", flush=True)
