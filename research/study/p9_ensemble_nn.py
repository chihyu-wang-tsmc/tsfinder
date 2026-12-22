"""P9a: the conformer-ensemble stage on the NN surface (torch-only process; zero DFT).

Pre-registered 2026-08-06 (gates G7-G10 in the study spec). The classical stage costs ~10 GPU-h per
reaction: DFT-refine + classify all five RitS samples, then DFT h-sweep + IRC on every revision
candidate. Here every one of those steps runs on the corrected NN surface, and DFT sees exactly one
geometry -- the champion (P9b).

Usage: python p9_ensemble_nn.py <rxn6|rxn7>

The decisive case is rxn 6: ranking by barrier alone picks s0 (+0.873), a certified saddle that does
NOT connect the reaction; the true TS is s4 (+0.892). Only a connectivity screen separates them, so
the screen -- not the ranking -- is what this stage has to get right (G7).
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch/study")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

CASE = sys.argv[1]
REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
RITS = f"{REPO}/.scratch/rits"
EV = 27.2114

CFG = {
    # key: RitS output key; pairs = (break1, break2, form1, form2) -- champions.py verbatim
    "rxn7": dict(key="rxn_ring_open_33", ep=f"{REPO}/.scratch/rxn7v/endpoints.npz",
                 pairs=[(13, 18), (1, 10), (13, 10), (1, 18)],
                 model=f"{OUT}/delta_hs32.pt", scale=-0.0062,
                 champ=f"{RITS}/audit_rxn_ring_open_33_s0.npz", champ_bar=1.291,
                 stored=[f"{RITS}/audit_rxn_ring_open_33_s{i}.npz" for i in range(5)]),
    "rxn6": dict(key="rxn_ring6_elim_33", ep=f"{REPO}/.scratch/rxn6/endpoints.npz",
                 pairs=[(5, 27), (6, 17), (5, 6), (27, 17)],
                 model=f"{OUT}/delta_fold_rxn6.pt", scale=-0.00896989526831922,
                 champ=f"{RITS}/audit_rxn_ring6_elim_33_s4.npz", champ_bar=0.892,
                 stored=[f"{RITS}/audit_rxn_ring6_elim_33_s{i}.npz" for i in range(5)]),
}[CASE]
CK = f"{OUT}/p9_{CASE}.npz"


def read_xyz(path):
    frames, lines, i = [], [l.rstrip("\n") for l in open(path)], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        frames.append(np.array([[float(v) for v in b.split()[1:4]] for b in lines[i + 2:i + 2 + n]]))
        i += 2 + n
    return frames


def fp(x, pairs):
    p = np.asarray(x, float).reshape(-1, 3)
    return [round(float(np.linalg.norm(p[a - 1] - p[b - 1])), 3) for a, b in pairs]


if __name__ == "__main__":
    t0 = time.time()
    import torch
    from p4a_eval import CorrectedPES
    from aimnet2calc import AIMNet2Calculator
    from atomistic_foundation.model.pes_model import PESModel
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import refine_saddle, _projected_modes
    from atomistic_foundation.saddle.verify import classify_stationary_point, _fd_hessian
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
    e_r = pes.energy(x_r)                      # NN zero: the same reactant complex the DFT stage used

    frames = read_xyz(f"{RITS}/out_{CFG['key']}.xyz")
    stored = {}
    for i, f in enumerate(CFG["stored"]):
        d = np.load(f, allow_pickle=True)
        if "x" in d.files:
            stored[i] = (np.asarray(d["x"], float).reshape(-1), float(d["bar"]), int(d["n_neg"]))
    print(f"[{CASE}] {len(frames)} RitS samples, {len(syms)} atoms; NN surface "
          f"{os.path.basename(CFG['model'])} scale={CFG['scale']:+.5f}", flush=True)
    print(f"[{CASE}] classical ground truth (DFT): "
          + ", ".join(f"s{i}: {b:+.3f} n_neg={n}" for i, (_, b, n) in sorted(stored.items())),
          flush=True)

    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}
    rows = []
    for si, f in enumerate(frames):
        tag = f"s{si}"
        if f"x_{tag}" in st:
            x, conv, nneg, bar = st[f"x_{tag}"], bool(st[f"conv_{tag}"]), int(st[f"nneg_{tag}"]), float(st[f"bar_{tag}"])
            print(f"[{tag}] checkpoint: conv={conv} n_neg={nneg} NN barrier {bar:+.3f} eV", flush=True)
        else:
            r = refine_saddle(pes, f.reshape(-1), fmax_tol=0.01, max_steps=60,
                              hessian_recompute=5, use_analytic=False)
            x, conv = r.x, bool(r.converged)
            if conv:
                sp = classify_stationary_point(pes, x, fmax_tol=0.05, use_analytic=False)
                nneg, bar = int(sp.n_negative), (pes.energy(x) - e_r) * EV
            else:
                nneg, bar = -1, 99.0
            st[f"x_{tag}"], st[f"conv_{tag}"], st[f"nneg_{tag}"], st[f"bar_{tag}"] = x, conv, nneg, bar
            np.savez(CK, **st)
            print(f"[{tag}] NN refine: conv={conv} steps={r.steps} fmax={r.fmax:.4f} "
                  f"n_neg={nneg} NN barrier {bar:+.3f} eV ({time.time()-t0:.0f}s)", flush=True)

        near = min(((perm_rmsd(x, xs, syms, n_restart=8)[0], i) for i, (xs, _, _) in stored.items()),
                   default=(np.nan, -1))
        rows.append(dict(s=si, conv=conv, n_neg=nneg, bar=bar, rmsd=float(near[0]), near=int(near[1])))
        print(f"[{tag}] nearest stored DFT landing: s{near[1]} at {near[0]:.3f} A", flush=True)

    # ---- NN connectivity screen on every NN-index-1 candidate ----
    print(f"\n[{CASE}] === NN connectivity screen (free, relaxed to fmax 0.002) ===", flush=True)
    for row in rows:
        si = row["s"]
        tag = f"s{si}"
        row["connects"] = None
        if not (row["conv"] and row["n_neg"] == 1):
            print(f"[{tag}] skipped (conv={row['conv']}, n_neg={row['n_neg']})", flush=True)
            continue
        if f"conn_{tag}" in st:
            row["connects"] = bool(st[f"conn_{tag}"])
            row["sides"] = json.loads(str(st[f"sides_{tag}"]))
            print(f"[{tag}] checkpoint: connects={row['connects']} {row['sides']}", flush=True)
            continue
        x = st[f"x_{tag}"]
        H = _fd_hessian(pes, x, 0.01)
        lam, V, Q = _projected_modes(H, x)
        v = Q @ V[:, 0]
        v /= np.linalg.norm(v)
        step = 0.30 / float(np.max(np.linalg.norm(v.reshape(-1, 3), axis=1)))
        sides = []
        for sgn, name in ((+1.0, "fwd"), (-1.0, "rev")):
            r = fire_minimize(pes, x + sgn * step * v, fmax_tol=0.002, max_iter=2000)
            core = fp(r.x, CFG["pairs"])
            dE = (r.energy - e_r) * EV
            made = core[2] < 2.2 and core[3] < 1.6            # champions.py verbatim
            intact = core[3] > 2.0 or core[2] > 2.5
            sides.append(dict(dir=name, dE=round(dE, 3), core=core, made=bool(made),
                              intact=bool(intact), conv=bool(r.converged), it=int(r.iterations)))
            print(f"[{tag}] IRC {name}: dE={dE:+.3f} eV core={core} made={made} intact={intact} "
                  f"(conv={r.converged}, {r.iterations} it, {time.time()-t0:.0f}s)", flush=True)
        connects = any(s["made"] for s in sides) and any(s["intact"] for s in sides)
        row["connects"], row["sides"] = connects, sides
        st[f"conn_{tag}"], st[f"sides_{tag}"] = connects, json.dumps(sides)
        np.savez(CK, **st)
        print(f"[{tag}] VERDICT: {'CONNECTS' if connects else 'conformer saddle (rejected)'}", flush=True)

    # ---- champion selection ----
    cands = [r for r in rows if r["conv"] and r["n_neg"] == 1 and r["connects"]]
    print(f"\n[{CASE}] ================ NN ENSEMBLE VERDICT ================", flush=True)
    for r in rows:
        print(f"  s{r['s']}: conv={r['conv']} n_neg={r['n_neg']:>2} NN {r['bar']:+.3f} eV "
              f"connects={r['connects']}  (nearest stored s{r['near']} {r['rmsd']:.3f} A)", flush=True)
    if not cands:
        print(f"[{CASE}] NO CANDIDATE SURVIVED THE SCREEN -- stage FAILS, reported as such", flush=True)
        champ = None
    else:
        champ = min(cands, key=lambda r: r["bar"])
        x_c = st[f"x_s{champ['s']}"]
        x_true = np.asarray(np.load(CFG["champ"], allow_pickle=True)["x"], float).reshape(-1)
        d_champ = perm_rmsd(x_c, x_true, syms, n_restart=8)[0]
        np.savez(f"{OUT}/p9_{CASE}_champ.npz", x=x_c, syms=np.array(syms), s=champ["s"],
                 nn_bar=champ["bar"], d_champ=d_champ)
        print(f"[{CASE}] NN champion: s{champ['s']} at NN {champ['bar']:+.3f} eV; "
              f"perm-RMSD to the classical connecting champion = {d_champ:.3f} A", flush=True)
        print(f"[{CASE}] G8 (<=0.6 A vs classical champion): "
              f"{'PASS' if d_champ <= 0.6 else 'FAIL'}", flush=True)

    json.dump(dict(case=CASE, rows=rows, champion=(champ or {}).get("s"),
                   e_react_nn=e_r, elapsed_s=time.time() - t0),
              open(f"{OUT}/p9_{CASE}_result.json", "w"), indent=1, default=float)
    print(f"[{CASE}] DONE {time.time()-t0:.0f}s (zero DFT)", flush=True)
