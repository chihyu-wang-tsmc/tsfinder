"""P16: re-certify the deliverable at the vendor's confirmed level (wb97x+d3bj/6-311+g(d,p)).

The vendor's acceptance standard is now known, so the deliverable moves to it. The pipeline's
stages 1-4 are level-free; this script redoes the two stages that carry the ruler:

  stage 5 for every ensemble SURVIVOR (not just the old champions -- conformer gaps are 0.04-0.2 eV
          and level shifts are the same size, so champions may reorder), plus IRC for each new
          champion;
  stage 0 references: the four reactant complexes and four monomers re-relaxed and certified
          (n_negative == 0) at the new level, so barriers divide by the right zeros.

Everything checkpointed; geometries start from the B3LYP stationary points, so refinements are
1-3 steps. rxn6 s4/s0 already refined at this level by P15 (checkpoint reused).
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

REPO = "/home/mcc/tsml-tsmc"
D = f"{REPO}/docs/results/data"
RITS = f"{REPO}/.scratch/rits"
EV = 27.211386245988
CM = 521.47
CK = f"{REPO}/.scratch/study/p16.npz"

# TS candidates per reaction: every classically certified index-1 conformer we hold.
TS = {
    "rxn4": dict(ep=f"{REPO}/.scratch/study/rxn4_endpoints_rebuilt.npz",
                 cands={"s0": f"{D}/rxn4_ts_s0_corrected.npz", "rotor": f"{D}/rxn4_ts_rotor.npz"},
                 pairs=[(5, 24), (6, 10), (5, 6), (10, 24)]),
    "rxn5": dict(ep=f"{REPO}/.scratch/rxn5/endpoints.npz",
                 cands={"s2": f"{D}/rxn5_ts_s2_corrected.npz", "s0": f"{RITS}/audit_rxn5_ring4_open_27_s0.npz",
                        "s1": f"{RITS}/audit_rxn5_ring4_open_27_s1.npz",
                        "s3": f"{RITS}/audit_rxn5_ring4_open_27_s3.npz",
                        "s4": f"{RITS}/audit_rxn5_ring4_open_27_s4.npz"},
                 pairs=[(9, 14), (1, 6), (6, 9), (1, 14)]),
    "rxn6": dict(ep=f"{REPO}/.scratch/rxn6/endpoints.npz",
                 cands={"s4": f"{D}/rxn6_ts_s4_certified.npz", "s0": f"{RITS}/audit_rxn_ring6_elim_33_s0.npz"},
                 pairs=[(5, 27), (6, 17), (5, 6), (17, 27)]),
    "rxn7": dict(ep=f"{REPO}/.scratch/rxn7v/endpoints.npz",
                 cands={f"s{i}": f"{RITS}/audit_rxn_ring_open_33_s{i}.npz" for i in range(5)},
                 pairs=[(13, 18), (1, 10), (10, 13), (1, 18)]),
}
MONO = {m: f"{D}/monomer_{m}_certified.npz" for m in ("silanol", "acyclic", "ring4", "ring6")}
BASIN = {r: f"{D}/{k}_reactant_basin_certified.npz" for r, k in
         [("rxn4", "rxn4"), ("rxn5", "rxn5"), ("rxn6", "rxn6"), ("rxn7", "rxn7")]}

def freqs(H, x, syms):
    from ase.data import atomic_masses, atomic_numbers
    from atomistic_foundation.saddle.refine import _projected_modes
    m = np.repeat([atomic_masses[atomic_numbers[s]] for s in syms], 3) ** -0.5
    lam, _, _ = _projected_modes((H * EV) * np.outer(m, m), x)
    return np.sign(lam) * CM * np.sqrt(np.abs(lam))

if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.refine import refine_saddle
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.verify import classify_stationary_point

    cfg = MethodConfig(functional="wb97x", basis="6-311+g(d,p)", df=True, disp="d3bj")
    be = get_backend("gpu")
    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}
    # reuse P15's already-refined rxn6 landings
    p15 = f"{REPO}/.scratch/study/p15.npz"
    if os.path.exists(p15):
        q = dict(np.load(p15, allow_pickle=True))
        for old, new in (("x_rxn6_s4_shipped", "ts_rxn6_s4_x"), ("x_rxn6_s0_disputed", "ts_rxn6_s0_x")):
            if old in q and new not in st:
                st[new] = q[old]
    out = {}

    # ---- minima: monomers and complexes -> relax + certify n_neg == 0 ----
    def do_min(tag, f, syms_src=None):
        d = np.load(f, allow_pickle=True)
        syms = tuple(str(s) for s in (d["syms"] if "syms" in d.files else
                     np.load(syms_src, allow_pickle=True)["syms"]))
        x0 = np.asarray(d["x"] if "x" in d.files else d["x_react"], float).reshape(-1)
        pes = CachedDFTPES(syms, cfg, be, max_cache=4096)
        if f"min_{tag}_x" in st:
            x = st[f"min_{tag}_x"]
        else:
            r = fire_minimize(pes, x0, fmax_tol=0.005, max_iter=400)
            x = r.x
            st[f"min_{tag}_x"] = x; np.savez(CK, **st)
        sp = classify_stationary_point(pes, x, fmax_tol=0.05)
        e = float(pes.energy(x))
        out[f"min_{tag}"] = dict(e=e, n_neg=int(sp.n_negative), fmax=float(sp.fmax))
        print(f"[min {tag:10s}] n_neg={sp.n_negative} fmax={sp.fmax:.4f} E={e:.6f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        del pes

    for m, f in MONO.items():
        do_min(f"mono_{m}", f)
    for r, f in BASIN.items():
        do_min(f"basin_{r}", f, syms_src=TS[r]["ep"])

    # ---- saddles: refine every candidate, certify, frequencies ----
    for rxn, c in TS.items():
        syms = tuple(np.load(c["ep"], allow_pickle=True)["syms"].tolist())
        for tag, f in c["cands"].items():
            d = np.load(f, allow_pickle=True)
            if "x" not in d.files:
                continue
            key = f"ts_{rxn}_{tag}_x"
            pes = CachedDFTPES(syms, cfg, be, max_cache=4096)
            if key in st:
                x = st[key]
            else:
                r = refine_saddle(pes, np.asarray(d["x"], float).reshape(-1), fmax_tol=0.005,
                                  max_steps=25, hessian_recompute=5, use_analytic=True)
                x = r.x
                st[key] = x; np.savez(CK, **st)
            sp = classify_stationary_point(pes, x, fmax_tol=0.05)
            H = np.asarray(pes.hessian(x))
            nu = freqs(H, x, syms)
            e = float(pes.energy(x))
            out[f"ts_{rxn}_{tag}"] = dict(e=e, n_neg=int(sp.n_negative), fmax=float(sp.fmax),
                                          imag_cm=float(nu[0]))
            print(f"[TS {rxn} {tag:5s}] n_neg={sp.n_negative} fmax={sp.fmax:.4f} "
                  f"imag {nu[0]:8.1f} cm^-1  E={e:.6f} ({time.time()-t0:.0f}s)", flush=True)
            del pes

    json.dump(out, open(f"{REPO}/.scratch/study/p16_results.json", "w"), indent=1)
    print(f"\nDONE {time.time()-t0:.0f}s -- barriers/champions computed in p16b", flush=True)
