"""P15: reproduce the vendor's rxn6 failure at THEIR level of theory (wb97x+d3bj / 6-311+g(d,p)).

The vendor re-verified at wB97X-D/6-311+G(d,p) (Psi4) ~ xc=wb97x, disp=d3bj (PySCF), not the
delivered B3LYP-D3(BJ)/def2-TZVP. Three TSs confirmed; rxn6's "converged to the wrong place".
rxn6 is exactly the reaction we flagged: reaction mode -128.8 cm^-1, an order softer than the
others, sitting on a near-degenerate conformer manifold (s0/s4 within 0.035 eV).

Questions, in order:
  1. At the vendor level, is our shipped s4 still an index-1 saddle nearby? (classify as-is, then
     refine -- refine mimics their Opt=(TS,CalcFC) -- and classify the landing.)
  2. Where does the landing sit relative to s4 and s0? (perm-RMSD; "wrong place" may be the s0
     conformer, a different conformer saddle, or a genuine walk-off.)
  3. Control: does rxn7's TS survive the same treatment at the vendor level? (They say yes; if our
     replication agrees, the procedure is faithful and rxn6's behaviour is real.)
"""
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

REPO = "/home/mcc/tsml-tsmc"
D = f"{REPO}/docs/results/data"
EV = 27.211386245988
CM = 521.47

CASES = [
    ("rxn6_s4_shipped", f"{D}/rxn6_ts_s4_certified.npz", f"{REPO}/.scratch/rxn6/endpoints.npz"),
    ("rxn6_s0_disputed", f"{REPO}/.scratch/rits/audit_rxn_ring6_elim_33_s0.npz",
     f"{REPO}/.scratch/rxn6/endpoints.npz"),
    ("rxn7_s0_control", f"{D}/rxn7v_ts_s0_corrected.npz", f"{REPO}/.scratch/rxn7v/endpoints.npz"),
]
REFS = {  # geometries to measure landings against
    "s4": f"{D}/rxn6_ts_s4_certified.npz",
    "s0": f"{REPO}/.scratch/rits/audit_rxn_ring6_elim_33_s0.npz",
}
CK = f"{REPO}/.scratch/study/p15.npz"

def freqs(H, x, syms):
    from ase.data import atomic_masses, atomic_numbers
    from atomistic_foundation.saddle.refine import _projected_modes
    m = np.repeat([atomic_masses[atomic_numbers[s]] for s in syms], 3) ** -0.5
    lam, _, _ = _projected_modes((H * EV) * np.outer(m, m), x)
    return np.sign(lam) * CM * np.sqrt(np.abs(lam))

if __name__ == "__main__":
    import os
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.refine import refine_saddle
    from atomistic_foundation.saddle.verify import classify_stationary_point
    from permrmsd import perm_rmsd

    try:
        cfg = MethodConfig(functional="wb97x", basis="6-311+g(d,p)", df=True, disp="d3bj")
        _probe_disp = True
    except Exception:
        _probe_disp = False
    be = get_backend("gpu")
    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}
    refx = {k: np.asarray(np.load(v, allow_pickle=True)["x"], float).reshape(-1)
            for k, v in REFS.items()}

    for tag, tsf, epf in CASES:
        ts = np.load(tsf, allow_pickle=True)
        x0 = np.asarray(ts["x"], float).reshape(-1)
        syms = tuple(np.load(epf, allow_pickle=True)["syms"].tolist())
        pes = CachedDFTPES(syms, cfg, be, max_cache=4096)
        print(f"\n===== {tag} ({len(syms)} atoms) @ wb97x+d3bj/6-311+g(d,p) =====", flush=True)

        # 1. as-is: how non-stationary is our geometry at their level, and what is its spectrum?
        sp0 = classify_stationary_point(pes, x0, fmax_tol=0.05)
        print(f"[as-is]  fmax={sp0.fmax:.4f}  n_neg={sp0.n_negative}  "
              f"low modes {np.round(sp0.vib_eigenvalues[:3], 5)}  ({time.time()-t0:.0f}s)", flush=True)

        # 2. their Opt=TS: refine from our geometry at their level
        if f"x_{tag}" in st:
            x1, steps, conv = st[f"x_{tag}"], int(st[f"st_{tag}"]), bool(st[f"cv_{tag}"])
            print(f"[refine] checkpoint ({steps} steps)", flush=True)
        else:
            r = refine_saddle(pes, x0, fmax_tol=0.005, max_steps=25, hessian_recompute=5,
                              use_analytic=True)
            x1, steps, conv = r.x, r.steps, bool(r.converged)
            st[f"x_{tag}"], st[f"st_{tag}"], st[f"cv_{tag}"] = x1, steps, conv
            np.savez(CK, **st)
            print(f"[refine] conv={conv} steps={steps} fmax={r.fmax:.4f} "
                  f"exact_H={r.exact_hessians} ({time.time()-t0:.0f}s)", flush=True)

        sp1 = classify_stationary_point(pes, x1, fmax_tol=0.05)
        H = np.asarray(pes.hessian(x1))
        nu = freqs(H, x1, syms)
        moved = perm_rmsd(x0, x1, syms, n_restart=8)[0]
        print(f"[landing] n_neg={sp1.n_negative}  fmax={sp1.fmax:.4f}  "
              f"imag {nu[0]:.1f} cm^-1  moved {moved:.3f} A from our geometry", flush=True)
        if tag.startswith("rxn6"):
            for k, xr in refx.items():
                print(f"[landing] perm-RMSD to {k}: {perm_rmsd(x1, xr, syms, n_restart=8)[0]:.3f} A",
                      flush=True)
        del pes
    print(f"\nDONE {time.time()-t0:.0f}s", flush=True)
