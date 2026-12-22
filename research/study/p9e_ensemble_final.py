"""P9e: the NN conformer-ensemble stage, amended design (zero DFT).

Usage: python p9e_ensemble_final.py <rxn6|rxn7>

Amendment of 2026-08-06, forced by P9d and consistent with the project's division of labour: the NN
does NO index screening. P9d measured that neither the Delta-corrected surface nor raw AIMNet2 can
count Hessian eigenvalues at the 0.01 Ha/A^2 level (10 and 3 negative modes respectively at a
DFT-certified index-1 champion), while BOTH give an h-stable dominant mode. So the stage screens on
what the surface can actually do:

  1. Bofill-refine all five RitS samples on the corrected surface        (P9a checkpoints, reused)
  2. connectivity screen: displace +-0.30 A along the DOMINANT (most negative) mode, relax free to
     fmax 0.002, apply champions.py's fingerprint criterion verbatim
  3. rank survivors by NN barrier
  4. DFT certifies exactly ONE geometry (P9b) -- index certification is DFT's job by construction

G7 is the decisive gate and is unchanged: for rxn 6 the screen must REJECT the s0-equivalent
landing (a certified saddle that does not connect) and RETAIN the s4-equivalent one.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch/study")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

from p9_ensemble_nn import CFG, CASE, OUT, EV, fp

CK = f"{OUT}/p9_{CASE}.npz"
CK2 = f"{OUT}/p9e_{CASE}.npz"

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
    e_r = pes.energy(x_r)

    st = dict(np.load(CK, allow_pickle=True))
    st2 = dict(np.load(CK2, allow_pickle=True)) if os.path.exists(CK2) else {}
    stored = {}
    for i, f in enumerate(CFG["stored"]):
        d = np.load(f, allow_pickle=True)
        if "x" in d.files:
            stored[i] = (np.asarray(d["x"], float).reshape(-1), float(d["bar"]), int(d["n_neg"]))

    print(f"[{CASE}] connectivity screen on all 5 NN landings (dominant mode, free relaxation to "
          f"fmax 0.002; no index gate)", flush=True)
    rows = []
    for si in range(5):
        tag = f"s{si}"
        x = st[f"x_{tag}"]
        bar = float(st[f"bar_{tag}"])
        row = dict(s=si, bar=bar, dft_n=(stored[si][2] if si in stored else None),
                   dft_bar=(stored[si][1] if si in stored else None))
        if f"conn_{tag}" in st2:
            row["connects"] = bool(st2[f"conn_{tag}"])
            row["sides"] = json.loads(str(st2[f"sides_{tag}"]))
            row["lam1"] = float(st2[f"lam1_{tag}"])
            print(f"[{tag}] checkpoint: connects={row['connects']}", flush=True)
            rows.append(row)
            continue
        lam, V, Q = _projected_modes(_fd_hessian(pes, x, 0.02), x)   # h=0.02: P9d's stable window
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
            print(f"[{tag}] {name}: dE={(r.energy-e_r)*EV:+.3f} eV core={core} made={made} "
                  f"intact={intact} (conv={r.converged}, {r.iterations} it)", flush=True)
        connects = any(s["made"] for s in sides) and any(s["intact"] for s in sides)
        row["connects"], row["sides"], row["lam1"] = connects, sides, float(lam[0])
        st2[f"conn_{tag}"], st2[f"sides_{tag}"], st2[f"lam1_{tag}"] = connects, json.dumps(sides), lam[0]
        np.savez(CK2, **st2)
        print(f"[{tag}] dominant NN mode {lam[0]:+.4f} -> "
              f"{'CONNECTS' if connects else 'REJECTED (does not connect)'} "
              f"({time.time()-t0:.0f}s)", flush=True)
        rows.append(row)

    x_true = np.asarray(np.load(CFG["champ"], allow_pickle=True)["x"], float).reshape(-1)
    print(f"\n[{CASE}] ================ NN ENSEMBLE VERDICT ================", flush=True)
    for r in rows:
        dstore = min(((perm_rmsd(st[f"x_s{r['s']}"], xs, syms, n_restart=8)[0], i)
                      for i, (xs, _, _) in stored.items()), default=(np.nan, -1))
        r["near"], r["rmsd_near"] = int(dstore[1]), float(dstore[0])
        print(f"  s{r['s']}: NN {r['bar']:+.3f} eV  mode {r['lam1']:+.4f}  connects={r['connects']}"
              f"   (DFT: n_neg={r['dft_n']}, "
              f"{('%+.3f eV' % r['dft_bar']) if r['dft_bar'] is not None else 'never converged'}; "
              f"nearest stored landing s{r['near']} at {r['rmsd_near']:.3f} A)", flush=True)

    cands = [r for r in rows if r["connects"]]
    champ = min(cands, key=lambda r: r["bar"]) if cands else None
    if champ is None:
        print(f"[{CASE}] NO CANDIDATE SURVIVED THE SCREEN — stage FAILS, reported as such", flush=True)
    else:
        x_c = st[f"x_s{champ['s']}"]
        d_champ = perm_rmsd(x_c, x_true, syms, n_restart=8)[0]
        np.savez(f"{OUT}/p9_{CASE}_champ.npz", x=x_c, syms=np.array(syms), s=champ["s"],
                 nn_bar=champ["bar"], d_champ=d_champ)
        print(f"[{CASE}] NN champion: s{champ['s']} at NN {champ['bar']:+.3f} eV; "
              f"{d_champ:.3f} A from the classical connecting champion "
              f"({CFG['champ_bar']:+.3f} eV)", flush=True)
        print(f"[{CASE}] G8 (<=0.6 A): {'PASS' if d_champ <= 0.6 else 'FAIL'}", flush=True)

    json.dump(dict(case=CASE, rows=rows, champion=(champ or {}).get("s"),
                   elapsed_s=time.time() - t0),
              open(f"{OUT}/p9e_{CASE}_result.json", "w"), indent=1, default=float)
    print(f"[{CASE}] DONE {time.time()-t0:.0f}s (zero DFT)", flush=True)
