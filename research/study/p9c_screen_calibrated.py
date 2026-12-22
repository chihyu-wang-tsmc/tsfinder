"""P9c: the amended NN ensemble screen — noise-floor-calibrated index + connectivity (zero DFT).

Usage: python p9c_screen_calibrated.py <rxn6|rxn7>

P9a measured that the NN Hessian's index is unusable at the DFT tolerance (neg_tol = 1e-3 Ha/A^2):
the rxn 6 samples land 0.15-0.27 A from their DFT landings — good geometry — yet classify as
n_neg = 6..12 where DFT says 1 or 2. A learned surface's curvature noise floor is far above 1e-3.

The amendment (spec, 2026-08-06), leak-free: calibrate the floor ON THE SURFACE ITSELF at a geometry
known to be a minimum by construction and with no DFT label — the relaxed reactant endpoint, a
pipeline input. Any negative eigenvalue there is noise, so neg_tol_NN = max(1e-3, |lam_min|).
Certified TS geometries are never used for calibration (for rxn 6 they are the held-out reaction).

Reuses P9a's refinement checkpoints; the only new NN work is the calibration Hessian, the per-sample
spectra, and the connectivity screens.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch/study")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

from p9_ensemble_nn import CFG, CASE, REPO, OUT, RITS, EV, fp   # same config, same case parsing

CK = f"{OUT}/p9_{CASE}.npz"
CK2 = f"{OUT}/p9c_{CASE}.npz"

if __name__ == "__main__":
    t0 = time.time()
    import torch
    from p4a_eval import CorrectedPES
    from aimnet2calc import AIMNet2Calculator
    from atomistic_foundation.model.pes_model import PESModel
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import _projected_modes
    from atomistic_foundation.saddle.verify import _fd_hessian
    from permrmsd import perm_rmsd

    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PESModel(hidden_scalars=32).to(DEV)
    model.load_state_dict(torch.load(CFG["model"], map_location=DEV))
    model.eval()
    calc = AIMNet2Calculator("aimnet2")

    ep = np.load(CFG["ep"], allow_pickle=True)
    syms = tuple(ep["syms"].tolist())
    x_r = np.asarray(ep["x_react"], float).reshape(-1)
    pes = CorrectedPES(calc, model, syms, DEV, scale=CFG["scale"])

    st = dict(np.load(CK, allow_pickle=True))
    st2 = dict(np.load(CK2, allow_pickle=True)) if os.path.exists(CK2) else {}

    # ---- calibration: the reactant endpoint, relaxed on the NN surface, IS a minimum ----
    if "neg_tol" in st2:
        neg_tol, lam_r = float(st2["neg_tol"]), st2["lam_r"]
        print(f"[{CASE}] checkpoint calibration: neg_tol_NN = {neg_tol:.5f}", flush=True)
    else:
        r = fire_minimize(pes, x_r, fmax_tol=0.002, max_iter=2000)
        lam_r = _projected_modes(_fd_hessian(pes, r.x, 0.01), r.x)[0]
        neg_tol = max(1e-3, float(abs(min(lam_r.min(), 0.0))))
        st2["neg_tol"], st2["lam_r"] = neg_tol, lam_r
        np.savez(CK2, **st2)
        print(f"[{CASE}] calibration on the relaxed reactant (fmax {r.fmax:.4f}, {r.iterations} it): "
              f"5 lowest NN modes {np.round(lam_r[:5], 5)} -> **neg_tol_NN = {neg_tol:.5f}** "
              f"({time.time()-t0:.0f}s)", flush=True)
    e_r = pes.energy(x_r)

    stored = {}
    for i, f in enumerate(CFG["stored"]):
        d = np.load(f, allow_pickle=True)
        if "x" in d.files:
            stored[i] = (np.asarray(d["x"], float).reshape(-1), float(d["bar"]), int(d["n_neg"]))

    # ---- re-classify every P9a landing against the calibrated floor ----
    rows = []
    for si in range(5):
        tag = f"s{si}"
        x = st[f"x_{tag}"]
        if f"lam_{tag}" in st2:
            lam = st2[f"lam_{tag}"]
        else:
            lam = _projected_modes(_fd_hessian(pes, x, 0.01), x)[0]
            st2[f"lam_{tag}"] = lam
            np.savez(CK2, **st2)
        n_cal = int((lam < -neg_tol).sum())
        n_raw = int(st[f"nneg_{tag}"])
        bar = float(st[f"bar_{tag}"])
        dft = stored.get(si)
        rows.append(dict(s=si, n_raw=n_raw, n_cal=n_cal, bar=bar, lam=lam[:4].tolist(),
                         dft_n=(dft[2] if dft else None), dft_bar=(dft[1] if dft else None)))
        print(f"[{tag}] NN modes {np.round(lam[:4], 5)}  index: raw(1e-3)={n_raw} "
              f"calibrated={n_cal}   DFT says {dft[2] if dft else 'did not converge'}", flush=True)

    # ---- connectivity screen on calibrated index-1 candidates ----
    print(f"\n[{CASE}] === NN connectivity screen (free, relaxed to fmax 0.002) ===", flush=True)
    for row in rows:
        si = row["s"]
        tag = f"s{si}"
        row["connects"] = None
        if row["n_cal"] != 1:
            print(f"[{tag}] not a calibrated index-1 point (n={row['n_cal']}) — skipped", flush=True)
            continue
        if f"conn_{tag}" in st2:
            row["connects"] = bool(st2[f"conn_{tag}"])
            row["sides"] = json.loads(str(st2[f"sides_{tag}"]))
            print(f"[{tag}] checkpoint: connects={row['connects']}", flush=True)
            continue
        x = st[f"x_{tag}"]
        lam, V, Q = _projected_modes(_fd_hessian(pes, x, 0.01), x)
        v = Q @ V[:, 0]
        v /= np.linalg.norm(v)
        step = 0.30 / float(np.max(np.linalg.norm(v.reshape(-1, 3), axis=1)))
        sides = []
        for sgn, name in ((+1.0, "fwd"), (-1.0, "rev")):
            r = fire_minimize(pes, x + sgn * step * v, fmax_tol=0.002, max_iter=2000)
            core = fp(r.x, CFG["pairs"])
            made = core[2] < 2.2 and core[3] < 1.6            # champions.py verbatim
            intact = core[3] > 2.0 or core[2] > 2.5
            sides.append(dict(dir=name, dE=round((r.energy - e_r) * EV, 3), core=core,
                              made=bool(made), intact=bool(intact), conv=bool(r.converged),
                              it=int(r.iterations)))
            print(f"[{tag}] IRC {name}: dE={(r.energy-e_r)*EV:+.3f} eV core={core} made={made} "
                  f"intact={intact} (conv={r.converged}, {r.iterations} it, "
                  f"{time.time()-t0:.0f}s)", flush=True)
        connects = any(s["made"] for s in sides) and any(s["intact"] for s in sides)
        row["connects"], row["sides"] = connects, sides
        st2[f"conn_{tag}"], st2[f"sides_{tag}"] = connects, json.dumps(sides)
        np.savez(CK2, **st2)
        print(f"[{tag}] VERDICT: {'CONNECTS' if connects else 'conformer saddle (rejected)'}",
              flush=True)

    # ---- champion ----
    x_true = np.asarray(np.load(CFG["champ"], allow_pickle=True)["x"], float).reshape(-1)
    cands = [r for r in rows if r["n_cal"] == 1 and r["connects"]]
    print(f"\n[{CASE}] ================ NN ENSEMBLE VERDICT (calibrated) ================", flush=True)
    for r in rows:
        print(f"  s{r['s']}: NN {r['bar']:+.3f} eV  index raw {r['n_raw']:>2} / cal {r['n_cal']:>2}"
              f"  connects={r['connects']}   (DFT: n_neg={r['dft_n']}, "
              f"{('%+.3f' % r['dft_bar']) if r['dft_bar'] is not None else 'no convergence'})",
              flush=True)
    champ = min(cands, key=lambda r: r["bar"]) if cands else None
    if champ is None:
        print(f"[{CASE}] NO CANDIDATE SURVIVED — stage FAILS, reported as such", flush=True)
    else:
        x_c = st[f"x_s{champ['s']}"]
        d_champ = perm_rmsd(x_c, x_true, syms, n_restart=8)[0]
        np.savez(f"{OUT}/p9_{CASE}_champ.npz", x=x_c, syms=np.array(syms), s=champ["s"],
                 nn_bar=champ["bar"], d_champ=d_champ)
        print(f"[{CASE}] NN champion: s{champ['s']} at NN {champ['bar']:+.3f} eV; perm-RMSD to the "
              f"classical connecting champion ({CFG['champ_bar']:+.3f} eV) = {d_champ:.3f} A",
              flush=True)
        print(f"[{CASE}] G7 (screen keeps the true champion, rejects conformer saddles): see rows",
              flush=True)
        print(f"[{CASE}] G8 (<=0.6 A): {'PASS' if d_champ <= 0.6 else 'FAIL'}", flush=True)

    json.dump(dict(case=CASE, neg_tol=neg_tol, rows=rows, champion=(champ or {}).get("s"),
                   elapsed_s=time.time() - t0),
              open(f"{OUT}/p9c_{CASE}_result.json", "w"), indent=1, default=float)
    print(f"[{CASE}] DONE {time.time()-t0:.0f}s (zero DFT)", flush=True)
