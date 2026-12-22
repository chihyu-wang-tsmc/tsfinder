"""rxn7v: bracket the sharp 10->11 drop, refine from the true top, certify, h-sweep if soft, IRC."""
import numpy as np, time
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from ts_finder.method.parallel import make_gradient_map
from atomistic_foundation.saddle.dft_pes import CachedDFTPES
from atomistic_foundation.saddle.minimize import fire_minimize
from atomistic_foundation.saddle.refine import refine_saddle, _projected_modes
from atomistic_foundation.saddle.verify import classify_stationary_point, _fd_hessian

if __name__ == "__main__":
    SCR = "/home/mcc/tsml-tsmc/.scratch/rxn7v"
    EV = 27.2114
    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    t0 = time.time()
    D = np.load(f"{SCR}/drive.npz", allow_pickle=True)
    E = np.load(f"{SCR}/endpoints.npz", allow_pickle=True)
    syms = tuple(D["syms"].tolist())
    e_react, e_prod = float(E["e_react"]), float(E["e_prod"])
    pes = CachedDFTPES(syms, cfg, be, max_cache=16384)
    gmap = make_gradient_map(syms, cfg, "gpu", workers=2)
    PAIRS = [(13, 10), (1, 18), (1, 10), (13, 18)]

    def rep(x):
        p = np.asarray(x).reshape(-1, 3)
        return {f"{a}-{b}": round(float(np.linalg.norm(p[a-1]-p[b-1])), 3) for a, b in PAIRS}

    # bracket 10 -> 11
    xa, xb = D["x_10"], D["x_11"]
    best = (float(D["e_10"]), xa)
    for f in np.linspace(0, 1, 9)[1:]:
        x = (1 - f) * xa + f * xb
        e = float(pes.energy(x))
        print(f"  t={f:.3f} dE={(e-e_react)*EV:+.3f}", flush=True)
        if e > best[0]:
            best = (e, x)
    print(f"bracket top dE={(best[0]-e_react)*EV:+.3f} eV ({time.time()-t0:.0f}s)", flush=True)

    res = refine_saddle(pes, best[1], fmax_tol=0.005, max_steps=15, hessian_recompute=5,
                        gradient_map=gmap)
    print(f"refine: fmax->{res.fmax:.4f} ({'CONV' if res.converged else 'NOT'}) steps={res.steps} "
          f"eh={res.exact_hessians} ({time.time()-t0:.0f}s)", flush=True)
    print(f"geometry {rep(res.x)}", flush=True)
    print(f"barrier fwd {(res.energy-e_react)*EV:+.3f} / rev {(res.energy-e_prod)*EV:+.3f} eV",
          flush=True)

    sp = classify_stationary_point(pes, res.x, gradient_map=gmap)
    print(f"classify: n_neg={sp.n_negative} lowest={np.round(sp.vib_eigenvalues[:5], 5)}",
          flush=True)
    np.savez(f"{SCR}/ts_refined.npz", x=res.x, e=res.energy, vib=sp.vib_eigenvalues,
             n_neg=sp.n_negative, syms=np.array(syms))
    if sp.n_negative == 1 or any(abs(v) < 5e-3 for v in sp.vib_eigenvalues[:3]):
        counts = {}
        for h in (0.005, 0.01, 0.02, 0.04):
            H = _fd_hessian(pes, res.x, h, gradient_map=gmap)
            lam, _, _ = _projected_modes(H, res.x)
            counts[h] = int((lam < -1e-3).sum())
        print(f"h-sweep: {counts}", flush=True)
    H = _fd_hessian(pes, res.x, 0.01, gradient_map=gmap)
    lam, V, Q = _projected_modes(H, res.x)
    v = Q @ V[:, 0]
    v /= np.linalg.norm(v)
    step = 0.25 / float(np.max(np.linalg.norm(v.reshape(-1, 3), axis=1)))
    for sign, tag in ((+1, "fwd"), (-1, "rev")):
        r = fire_minimize(pes, res.x + sign * step * v, fmax_tol=0.01, max_iter=400)
        e_land = float(pes.energy(r.x))
        print(f"IRC {tag}: dE={(e_land-e_react)*EV:+.3f} eV  {rep(r.x)}", flush=True)
    print(f"DONE TOTAL {time.time()-t0:.0f}s", flush=True)
