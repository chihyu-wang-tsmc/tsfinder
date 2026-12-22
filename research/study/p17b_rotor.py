"""P17b: identify and hop rxn7_dehydro's parasitic -0.0019 mode.

p17's +-0.25 A displacement refined straight back to index-2 with the soft mode shrunk, not gone --
the batch-1 rotor signature (a ~10 meV 3-fold well needs the displacement to clear the rotor RIDGE,
or the refiner just slides back). Standing rule: read the eigenvector first, then enumerate/hop,
never Newton a flat direction.
"""
import sys, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

REPO = "/home/mcc/tsml-tsmc"
EV = 27.211386245988

if __name__ == "__main__":
    t0 = time.time()
    from tsfind.surfaces import make_surface
    from tsfind import certify as C
    from tsfind import reactions as R
    from tsfind.run import Checkpoint
    from atomistic_foundation.saddle.refine import refine_saddle, _projected_modes
    from atomistic_foundation.saddle.verify import classify_stationary_point

    rx = R.load("rxn7_dehydro_54")
    st = Checkpoint(f"{REPO}/.scratch/study/p17.npz")
    st2 = Checkpoint(f"{REPO}/.scratch/study/p17b.npz")
    x0 = np.asarray(st.get("ref_1"), float).reshape(-1)      # the lower of p17's two landings
    e_react = float(Checkpoint(f"{REPO}/runs/rxn7_dehydro_54/checkpoint.npz").get("endpoint_react_e"))
    pes = make_surface("dft", rx.symbols)

    H = np.asarray(pes.hessian(x0))
    lam, V, Q = _projected_modes(H, x0)
    v2 = Q @ V[:, 1]
    v2 /= np.linalg.norm(v2)
    disp = np.sum(v2.reshape(-1, 3) ** 2, axis=1)
    order = np.argsort(disp)[::-1]
    print(f"spectrum {np.round(lam[:3], 5)}; mode-2 motion by atom (map#:sym:frac):", flush=True)
    print("  " + "  ".join(f"{i+1}:{rx.symbols[i]}:{disp[i]:.2f}" for i in order[:10]), flush=True)
    react_atoms = {a - 1 for p in rx.changing for a in p}
    print(f"  fraction on reacting atoms: {disp[list(react_atoms)].sum():.1%}", flush=True)

    # hop: large displacement along the soft mode, normalised by max per-atom step
    scale = 0.9 / float(np.max(np.linalg.norm(v2.reshape(-1, 3), axis=1)))
    best = None
    for sgn in (+1.0, -1.0):
        key = f"hop_{int(sgn)}"
        if st2.get(key) is not None:
            x1 = st2.get(key)
        else:
            r = refine_saddle(pes, x0 + sgn * scale * v2, fmax_tol=0.005, max_steps=20,
                              hessian_recompute=5, use_analytic=True)
            x1 = r.x
            st2.put(key, x1)
        sp = classify_stationary_point(pes, x1, fmax_tol=0.05)
        e = float(pes.energy(x1))
        print(f"[hop {sgn:+.0f}] n_neg={sp.n_negative} modes {np.round(sp.vib_eigenvalues[:3], 5)} "
              f"barrier {(e - e_react) * EV:+.3f} eV ({time.time()-t0:.0f}s)", flush=True)
        if sp.n_negative == 1 and (best is None or e < best[1]):
            best = (x1, e, sp)

    if best is None:
        print("still index-2 after the hop -- the mode needs the h-independent argument instead: "
              "record spectrum + eigenvector analysis and escalate", flush=True)
        sys.exit(1)
    x, e, sp = best
    conn, _ = C.irc(pes, rx, x, checkpoint=st2, tag="hop")
    print(f"\nCERTIFIED: n_neg=1, mode {sp.vib_eigenvalues[0]:+.4f}, "
          f"barrier {(e - e_react) * EV:+.3f} eV vs complex, IRC connects={conn}", flush=True)
    np.savez(f"{REPO}/.scratch/study/p17b_result.npz", x=x, e=e, connects=conn,
             vib=sp.vib_eigenvalues)
    print(f"DONE {time.time()-t0:.0f}s", flush=True)
