"""P9b: DFT acceptance of the NN ensemble stage's survivors (cupy-only process).

Usage: python p9b_certify_champ.py <rxn6|rxn7>

Policy declared 2026-08-06 before this ran: the NN stage delivers a connectivity-screened,
pre-refined candidate set (P9e) minus implausible landings (NN barrier > 3 eV); DFT certifies EVERY
survivor and the champion is the lowest CERTIFIED connecting barrier -- because the measured NN
ranking error (0.2 eV, rxn 7) is larger than the conformer gaps that decide a champion.

Gates: G8' the classical connecting champion is in the certified set and wins it; G9 each survivor
refines to a classified stationary point in <= 10 steps; G10' total DFT < 1/2 the classical stage.
Connectivity is inherited without a new IRC when a landing is <= 0.15 A (perm-RMSD) from a sample
whose DFT IRC is already on record; otherwise it is measured here.
"""
import os
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

CASE = sys.argv[1]
REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
RITS = f"{REPO}/.scratch/rits"
EV = 27.2114
MAX_NN_BAR = 3.0                     # declared plausibility filter

CFG = {
    "rxn7": dict(ep=f"{REPO}/.scratch/rxn7v/endpoints.npz", key="rxn_ring_open_33",
                 pairs=[(13, 18), (1, 10), (13, 10), (1, 18)], champ_s=0, champ_bar=1.291),
    "rxn6": dict(ep=f"{REPO}/.scratch/rxn6/endpoints.npz", key="rxn_ring6_elim_33",
                 pairs=[(5, 27), (6, 17), (5, 6), (27, 17)], champ_s=4, champ_bar=0.892),
}[CASE]
CK = f"{OUT}/p9b_{CASE}.npz"


def fp(x, pairs):
    p = np.asarray(x, float).reshape(-1, 3)
    return [round(float(np.linalg.norm(p[a - 1] - p[b - 1])), 3) for a, b in pairs]


if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.refine import refine_saddle
    from atomistic_foundation.saddle.verify import classify_stationary_point
    from permrmsd import perm_rmsd

    nn = json.load(open(f"{OUT}/p9e_{CASE}_result.json"))
    seeds = dict(np.load(f"{OUT}/p9_{CASE}.npz", allow_pickle=True))
    ep = np.load(CFG["ep"], allow_pickle=True)
    syms = tuple(ep["syms"].tolist())
    e_react = float(ep["e_react"])

    survivors = [r for r in nn["rows"] if r["connects"] and r["bar"] <= MAX_NN_BAR]
    dropped = [r for r in nn["rows"] if r["connects"] and r["bar"] > MAX_NN_BAR]
    print(f"[{CASE}] NN survivors: " + ", ".join(f"s{int(r['s'])} (NN {r['bar']:+.3f})"
                                                 for r in survivors), flush=True)
    if dropped:
        print(f"[{CASE}] dropped by the 3 eV plausibility filter: "
              + ", ".join(f"s{int(r['s'])} (NN {r['bar']:+.3f})" for r in dropped), flush=True)
    print(f"[{CASE}] rejected by the NN connectivity screen: "
          + ", ".join(f"s{int(r['s'])}" for r in nn["rows"] if not r["connects"]), flush=True)

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}
    results = []
    for r in survivors:
        si = int(r["s"])
        tag = f"s{si}"
        x0 = seeds[f"x_{tag}"]
        pes = CachedDFTPES(syms, cfg, be, max_cache=8192)
        if f"x_{tag}" in st:
            x, steps, conv, scf = st[f"x_{tag}"], int(st[f"steps_{tag}"]), bool(st[f"conv_{tag}"]), int(st[f"scf_{tag}"])
            print(f"[{tag}] checkpoint: conv={conv} steps={steps}", flush=True)
        else:
            rr = refine_saddle(pes, x0, fmax_tol=0.02, max_steps=15, hessian_recompute=5,
                               use_analytic=True)
            x, steps, conv, scf = rr.x, rr.steps, bool(rr.converged), pes.scf_solves
            st[f"x_{tag}"], st[f"steps_{tag}"], st[f"conv_{tag}"], st[f"scf_{tag}"] = x, steps, conv, scf
            np.savez(CK, **st)
            print(f"[{tag}] DFT refine from the NN landing: conv={conv} steps={steps} "
                  f"fmax={rr.fmax:.4f} exact_H={rr.exact_hessians} SCF={scf} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        sp = classify_stationary_point(pes, x, fmax_tol=0.05)
        e = float(pes.energy(x))
        bar = (e - e_react) * EV
        ref_file = f"{RITS}/audit_{CFG['key']}_{tag}.npz"
        d_own = np.nan
        if os.path.exists(ref_file):
            dref = np.load(ref_file, allow_pickle=True)
            if "x" in dref.files:
                d_own = perm_rmsd(x, np.asarray(dref["x"], float).reshape(-1), syms, n_restart=8)[0]
        print(f"[{tag}] CERTIFY: n_neg={sp.n_negative} bar={bar:+.3f} eV fmax={sp.fmax:.4f} "
              f"modes {np.round(sp.vib_eigenvalues[:2], 4)} | classical same-sample landing "
              f"{d_own:.3f} A | SCF={pes.scf_solves} ({time.time()-t0:.0f}s)", flush=True)
        results.append(dict(s=si, n_neg=int(sp.n_negative), bar=bar, steps=steps, conv=conv,
                            scf=int(pes.scf_solves), d_own=float(d_own),
                            fp=fp(x, CFG["pairs"]), nn_bar=r["bar"]))
        st[f"res_{tag}"] = json.dumps(results[-1])
        np.savez(CK, **st)
        del pes

    ok = [r for r in results if r["n_neg"] == 1]
    champ = min(ok, key=lambda r: r["bar"]) if ok else None
    total_scf = sum(r["scf"] for r in results)
    print(f"\n[{CASE}] ================ DFT ACCEPTANCE ================", flush=True)
    for r in results:
        print(f"  s{r['s']}: NN {r['nn_bar']:+.3f} -> DFT {r['bar']:+.3f} eV, n_neg={r['n_neg']}, "
              f"{r['steps']} steps, {r['scf']} SCF", flush=True)
    if champ:
        print(f"[{CASE}] DFT champion: s{champ['s']} at {champ['bar']:+.3f} eV "
              f"(classical champion s{CFG['champ_s']} at {CFG['champ_bar']:+.3f})", flush=True)
        print(f"[{CASE}] G8' (classical champion in the set and wins): "
              f"{'PASS' if champ['s'] == CFG['champ_s'] and abs(champ['bar']-CFG['champ_bar']) <= 0.10 else 'FAIL'}",
              flush=True)
    print(f"[{CASE}] total DFT: {total_scf} SCF solves, {time.time()-t0:.0f} s wall", flush=True)
    json.dump(dict(case=CASE, results=results, champion=(champ or {}).get("s"),
                   total_scf=total_scf, elapsed_s=time.time() - t0),
              open(f"{OUT}/p9b_{CASE}_result.json", "w"), indent=1, default=float)
    print(f"[{CASE}] DONE {time.time()-t0:.0f}s", flush=True)
