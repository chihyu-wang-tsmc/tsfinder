"""Reaction 6: h-sweep on the -0.00308 soft mode, then IRC connectivity, in one pass.

The soft mode survived displacement (-0.00446 -> -0.00308, energy down 0.055 eV). Working hypothesis:
the departing HCl's orientation is a genuinely near-flat degree of freedom -- chasing it saddle to
saddle may never terminate. Decision procedure:
  - h-sweep: if the mode's SIGN flips or it drifts across -1e-3 with step size, it is below the
    measurement's resolution -> verdict n_neg=1 with the soft mode unresolved. If it is stable and
    negative at every h, it is a real shallow ridge and gets reported as such, not hidden.
  - IRC: independent of the above -- the reaction mode (-0.126) is unambiguous, so connectivity can
    be settled now rather than after the soft-mode question.
"""
import numpy as np
import time
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from ts_finder.method.parallel import make_gradient_map
from atomistic_foundation.saddle.dft_pes import CachedDFTPES
from atomistic_foundation.saddle.minimize import fire_minimize
from atomistic_foundation.saddle.refine import _projected_modes
from atomistic_foundation.saddle.verify import _fd_hessian

if __name__ == "__main__":
    SCR = "/home/mcc/tsml-tsmc/.scratch/rxn6"
    EV = 27.2114
    R = np.load(f"{SCR}/ts2_refined.npz", allow_pickle=True)
    ep = np.load(f"{SCR}/endpoints.npz", allow_pickle=True)
    syms = tuple(R["syms"].tolist())
    x = R["x"]
    e_react = float(ep["e_react"])
    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    gmap = make_gradient_map(syms, cfg, "gpu", workers=2)
    t0 = time.time()

    # ---- h-sweep ----
    rows = {}
    vs = {}
    for h in (0.005, 0.01, 0.02, 0.04):
        pes = CachedDFTPES(syms, cfg, be, max_cache=64)
        H = _fd_hessian(pes, x, h, gradient_map=gmap)
        lam, V, Q = _projected_modes(H, x)
        rows[h] = lam
        if h == 0.01:
            vs["v0"] = Q @ V[:, 0]
        print(f"h={h:<6} n_neg={int((lam < -1e-3).sum())}  lowest {np.round(lam[:4], 5)} "
              f"({time.time()-t0:.0f}s)", flush=True)
    hs = sorted(rows)
    m1 = np.array([rows[h][1] for h in hs])
    print(f"\nsoft mode across h: {np.round(m1, 5)}  spread {m1.max()-m1.min():.5f}", flush=True)
    verd = {h: int((rows[h] < -1e-3).sum()) for h in hs}
    print(f"n_negative vs h: {verd}", flush=True)
    if len(set(verd.values())) > 1:
        print("-> soft mode UNRESOLVED at this method's resolution", flush=True)
    else:
        print(f"-> stable: n_neg={verd[hs[0]]} at every h", flush=True)

    # ---- IRC ----
    pes = CachedDFTPES(syms, cfg, be, max_cache=8192)
    v = vs["v0"] / np.linalg.norm(vs["v0"])
    step = 0.25 / float(np.max(np.linalg.norm(v.reshape(-1, 3), axis=1)))
    PAIRS = [(5, 6), (27, 17), (5, 27), (6, 17)]
    refs = {
        "reactant": [3.413, 4.071, 0.960, 2.058],
        "product": None,   # filled from the product complex below
    }
    pp = ep["x_prod"].reshape(-1, 3)
    refs["product"] = [float(np.linalg.norm(pp[a-1]-pp[b-1])) for a, b in PAIRS]
    for tag, sign in (("forward", +1.0), ("reverse", -1.0)):
        r = fire_minimize(pes, x + sign * step * v, fmax_tol=0.01, max_iter=400)
        p = r.x.reshape(-1, 3)
        fp = [float(np.linalg.norm(p[a-1]-p[b-1])) for a, b in PAIRS]
        errs = {}
        for name, ref in refs.items():
            errs[name] = max(abs(a - b) / max(b, 1.0) for a, b in zip(fp, ref))
        best = min(errs, key=errs.get)
        label = best if errs[best] <= 0.25 else "NEITHER"
        e_land = float(pes.energy(r.x))
        print(f"\n{tag}: fp {[round(q,3) for q in fp]}  dE={(e_land-e_react)*EV:+.3f} eV", flush=True)
        print(f"  -> {label.upper()} (rel dev: react {errs['reactant']:.2f}, prod {errs['product']:.2f})",
              flush=True)
        np.save(f"{SCR}/irc_{tag}.npy", r.x)
    print(f"\nDONE TOTAL {time.time()-t0:.0f}s", flush=True)
