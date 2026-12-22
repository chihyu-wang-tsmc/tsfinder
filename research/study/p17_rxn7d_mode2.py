"""P17: kill rxn7_dehydro s4's second negative mode.

DFT refine landed an index-2 saddle at +6.277 eV (mode1 -0.520 -- a strong reaction mode). The
standard treatment for the batch-1 rxn3 pathology: displace along mode 2 both ways, re-refine,
keep whichever lands index-1 lower; then IRC it.
"""
import sys, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

REPO = "/home/mcc/tsml-tsmc"
EV = 27.211386245988
CK = f"{REPO}/.scratch/study/p17.npz"

if __name__ == "__main__":
    import os
    t0 = time.time()
    from tsfind.surfaces import make_surface
    from tsfind import certify as C
    from tsfind import reactions as R
    from tsfind.run import Checkpoint
    from atomistic_foundation.saddle.refine import refine_saddle, _projected_modes
    from atomistic_foundation.saddle.verify import classify_stationary_point

    rx = R.load("rxn7_dehydro_54")
    ck_run = Checkpoint(f"{REPO}/runs/rxn7_dehydro_54/checkpoint.npz")
    x0 = np.asarray(ck_run.get("cert_x_4"), float).reshape(-1)
    e_react = float(ck_run.get("endpoint_react_e"))
    st = Checkpoint(CK)
    pes = make_surface("dft", rx.symbols)

    H = np.asarray(pes.hessian(x0))
    lam, V, Q = _projected_modes(H, x0)
    print(f"index-2 spectrum: {np.round(lam[:4], 5)}  ({time.time()-t0:.0f}s)", flush=True)
    v2 = Q @ V[:, 1]
    v2 /= np.linalg.norm(v2)

    best = None
    for sgn in (+1.0, -1.0):
        key = f"ref_{int(sgn)}"
        if st.get(key) is not None:
            x1 = st.get(key)
        else:
            r = refine_saddle(pes, x0 + sgn * 0.25 * v2, fmax_tol=0.005, max_steps=20,
                              hessian_recompute=5, use_analytic=True)
            x1 = r.x
            st.put(key, x1)
        sp = classify_stationary_point(pes, x1, fmax_tol=0.05)
        e = float(pes.energy(x1))
        print(f"[{sgn:+.0f}] n_neg={sp.n_negative} fmax={sp.fmax:.4f} "
              f"modes {np.round(sp.vib_eigenvalues[:3], 5)} barrier {(e-e_react)*EV:+.3f} eV "
              f"({time.time()-t0:.0f}s)", flush=True)
        if sp.n_negative == 1 and (best is None or e < best[1]):
            best = (x1, e, sp)

    if best is None:
        print("NEITHER displacement lands index-1 -- report and stop", flush=True)
        sys.exit(1)
    x, e, sp = best
    conn, sides = C.irc(pes, rx, x, checkpoint=st, tag="mode2")
    print(f"\nCERTIFIED CANDIDATE: n_neg=1, mode {sp.vib_eigenvalues[0]:+.4f}, "
          f"barrier {(e-e_react)*EV:+.3f} eV vs complex, IRC connects={conn}", flush=True)
    np.savez(f"{REPO}/.scratch/study/p17_result.npz", x=x, e=e, connects=conn,
             vib=sp.vib_eigenvalues)
    print(f"DONE {time.time()-t0:.0f}s", flush=True)
