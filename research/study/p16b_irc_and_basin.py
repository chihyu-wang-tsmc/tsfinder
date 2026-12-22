"""P16b: close the three gaps P16 opened at the vendor level (wb97x+d3bj/6-311+g(d,p)).

  1. rxn5's reactant basin relaxed to a SADDLE (n_neg=1) -- the same failure mode the 2026-07-31
     audit found at B3LYP. Descend along the mode, re-relax, certify n_neg=0.
  2. rxn6's ranking FLIPPED: s0 now sits 0.071 eV below s4. Champion needs connectivity at this
     level: DFT IRC for both s0 and s4.
  3. Champion IRCs for rxn4 s0, rxn5 s2, rxn7 s0, so the new-level certificates carry their own
     connectivity rather than inheriting B3LYP's.
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

REPO = "/home/mcc/tsml-tsmc"
EV = 27.211386245988
CK = f"{REPO}/.scratch/study/p16b.npz"
P16 = f"{REPO}/.scratch/study/p16.npz"

IRC_JOBS = [  # (p16 key, tsfind reaction name, endpoints for syms)
    ("ts_rxn6_s0_x", "rxn_ring6_elim_33", f"{REPO}/.scratch/rxn6/endpoints.npz"),
    ("ts_rxn6_s4_x", "rxn_ring6_elim_33", f"{REPO}/.scratch/rxn6/endpoints.npz"),
    ("ts_rxn5_s2_x", "rxn5_ring4_open_27", f"{REPO}/.scratch/rxn5/endpoints.npz"),
    ("ts_rxn7_s0_x", "rxn_ring_open_33", f"{REPO}/.scratch/rxn7v/endpoints.npz"),
    ("ts_rxn4_s0_x", "rxn4_acyclic_26", f"{REPO}/.scratch/study/rxn4_endpoints_rebuilt.npz"),
]

if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import _projected_modes
    from atomistic_foundation.saddle.verify import classify_stationary_point
    from tsfind import certify as C
    from tsfind import reactions as R
    from tsfind.run import Checkpoint

    cfg = MethodConfig(functional="wb97x", basis="6-311+g(d,p)", df=True, disp="d3bj")
    be = get_backend("gpu")
    st = Checkpoint(CK)
    p16 = dict(np.load(P16, allow_pickle=True))
    out = {}

    # ---- 1. rxn5 basin: descend off the saddle, certify a real minimum ----
    syms5 = tuple(np.load(f"{REPO}/.scratch/rxn5/endpoints.npz", allow_pickle=True)["syms"].tolist())
    pes = CachedDFTPES(syms5, cfg, be, max_cache=4096)
    if st.get("basin5_x") is not None:
        x = st.get("basin5_x")
        print("[basin rxn5] checkpoint", flush=True)
    else:
        x0 = np.asarray(p16["min_basin_rxn5_x"], float).reshape(-1)
        H = np.asarray(pes.hessian(x0))
        lam, V, Q = _projected_modes(H, x0)
        v = Q @ V[:, 0]; v /= np.linalg.norm(v)
        best = None
        for s in (+0.25, -0.25):
            r = fire_minimize(pes, x0 + s * v, fmax_tol=0.005, max_iter=500)
            if best is None or r.energy < best.energy:
                best = r
        x = best.x
        st.put("basin5_x", x)
        print(f"[basin rxn5] descended, dE={(best.energy-float(pes.energy(x0)))*EV:+.3f} eV "
              f"({time.time()-t0:.0f}s)", flush=True)
    sp = classify_stationary_point(pes, x, fmax_tol=0.05)
    e5 = float(pes.energy(x))
    out["basin_rxn5"] = dict(e=e5, n_neg=int(sp.n_negative), fmax=float(sp.fmax))
    print(f"[basin rxn5] n_neg={sp.n_negative} fmax={sp.fmax:.4f} E={e5:.6f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    del pes

    # ---- 2+3. champion IRCs at the vendor level ----
    for key, rname, epf in IRC_JOBS:
        tag = key.replace("ts_", "").replace("_x", "")
        if st.get(f"irc_{tag}_done") is not None:
            print(f"[IRC {tag}] checkpoint: connects={bool(st.get(f'irc_{tag}_conn'))}", flush=True)
            out[f"irc_{tag}"] = dict(connects=bool(st.get(f"irc_{tag}_conn")))
            continue
        rx = R.load(rname)
        syms = tuple(np.load(epf, allow_pickle=True)["syms"].tolist())
        x = np.asarray(p16[key], float).reshape(-1)
        pes = CachedDFTPES(syms, cfg, be, max_cache=4096)
        print(f"[IRC {tag}] running ({len(syms)} atoms)…", flush=True)
        conn, sides = C.irc(pes, rx, x, checkpoint=st, tag=tag)
        st.put(f"irc_{tag}_done", 1, f"irc_{tag}_conn", bool(conn))
        out[f"irc_{tag}"] = dict(connects=bool(conn), sides=sides)
        print(f"[IRC {tag}] connects={conn} ({time.time()-t0:.0f}s)", flush=True)
        del pes

    json.dump(out, open(f"{REPO}/.scratch/study/p16b_results.json", "w"), indent=1, default=str)
    print(f"\nDONE {time.time()-t0:.0f}s", flush=True)
