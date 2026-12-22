"""P11: the whole NN pipeline on an OMol25 surface, untrained on our data (zero DFT).

Usage: python p11_esen_pipeline.py <rxn7|rxn6> [model]

The 2026-08-07 probe measured eSEN(OMol25) at 5x lower force error than our trained
AIMNet2+Delta surface at the certified saddles, and the only ranking error below the conformer gaps.
This runs the two stages that surface has to support, unchanged, to see what that buys:

  STAGE 1 (drive):    the production restrained continuation drive + Bofill refine -> a seed.
                      Incumbent result to beat: seed 0.149 A from the certified TS (rxn 7).
  STAGE 2 (ensemble): refine all five RitS samples, connectivity-screen on the dominant mode, rank.
                      Incumbent: screen correct, ranking MISSED the champion (s2 over s0).

Everything is scored against already-certified geometries; nothing about any TS enters the search.
No Delta-correction, no training of any kind -- if this wins, the trained component was replaceable.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch/study")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

CASE = sys.argv[1] if len(sys.argv) > 1 else "rxn7"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "esen-sm-conserving-all-omol"
REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
RITS = f"{REPO}/.scratch/rits"
D = f"{REPO}/docs/results/data"
EV = 27.2114

CFG = {
    "rxn7": dict(ep=f"{REPO}/.scratch/rxn7v/endpoints.npz",
                 drive=[(13, 10), (1, 18)],                    # forming bonds, ring free
                 fp=[(13, 18), (1, 10), (13, 10), (1, 18)],    # b1,b2,f1,f2
                 refs=[f"{D}/rxn7v_ts_verified.npz", f"{D}/rxn7v_ts_s0_corrected.npz"],
                 key="rxn_ring_open_33", champ=0, champ_bar=1.291,
                 incumbent_seed=0.149),
    "rxn6": dict(ep=f"{REPO}/.scratch/rxn6/endpoints.npz",
                 drive=[(5, 6), (27, 17)],
                 fp=[(5, 27), (6, 17), (5, 6), (27, 17)],
                 refs=[f"{RITS}/audit_rxn_ring6_elim_33_s4.npz"],
                 key="rxn_ring6_elim_33", champ=4, champ_bar=0.892,
                 incumbent_seed=1.31),
}[CASE]
K, N = 8.0, 13
CK = f"{OUT}/p11_{CASE}.npz"

from p5_drive_nn import Restrained            # the verbatim production restraint wrapper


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
    from esen_pes import ESENPES
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import refine_saddle, _projected_modes
    from atomistic_foundation.saddle.verify import _fd_hessian
    from permrmsd import perm_rmsd

    ep = np.load(CFG["ep"], allow_pickle=True)
    syms = tuple(ep["syms"].tolist())
    x_r = np.asarray(ep["x_react"], float).reshape(-1)
    x_p = np.asarray(ep["x_prod"], float).reshape(-1)
    refs = [np.asarray(np.load(f, allow_pickle=True)["x"], float).reshape(-1) for f in CFG["refs"]]

    pes = ESENPES(syms, model=MODEL)
    e_r = pes.energy(x_r)
    print(f"[{CASE}] surface = {MODEL} (OMol25, wB97M-V/def2-TZVPD), NO training on our data, "
          f"NO Delta-correction. {len(syms)} atoms.", flush=True)

    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}

    # ================= STAGE 1: restrained continuation drive + Bofill refine =================
    PAIRS = CFG["drive"]
    p0, pp = x_r.reshape(-1, 3), x_p.reshape(-1, 3)
    START = [float(np.linalg.norm(p0[a - 1] - p0[b - 1])) for a, b in PAIRS]
    END = [float(np.linalg.norm(pp[a - 1] - pp[b - 1])) for a, b in PAIRS]
    print(f"[{CASE}] drive: " + ", ".join(f"{a}-{b} {s:.2f}->{e:.2f}"
                                          for (a, b), s, e in zip(PAIRS, START, END)), flush=True)
    x, es = x_r.copy(), []
    for n in range(N):
        f = n / (N - 1)
        tgt = [a + f * (b - a) for a, b in zip(START, END)]
        if f"x_{n}" in st:
            x, e = st[f"x_{n}"], float(st[f"e_{n}"])
        else:
            r = fire_minimize(Restrained(pes, PAIRS, tgt, K), x, fmax_tol=0.01, max_iter=300)
            x = r.x
            e = pes.energy(x)
            st[f"x_{n}"], st[f"e_{n}"] = x, e
            np.savez(CK, **st)
            print(f"[{CASE} {n:2d}] dE={(e-e_r)*EV:+.3f} eV  {fp(x, CFG['fp'])}  it={r.iterations}",
                  flush=True)
        es.append(e)
    es = np.array(es)
    top = int(np.argmax(es))
    d_top = min(perm_rmsd(st[f"x_{top}"], xr, syms, n_restart=8)[0] for xr in refs)
    print(f"[{CASE}] drive top: pt {top}, dE={(es[top]-e_r)*EV:+.3f} eV, "
          f"nearest certified TS {d_top:.3f} A  ({time.time()-t0:.0f}s)", flush=True)

    if "x_seed" in st:
        x_seed = st["x_seed"]
    else:
        r = refine_saddle(pes, st[f"x_{top}"], fmax_tol=0.01, max_steps=40, hessian_recompute=5,
                          use_analytic=False)
        x_seed = r.x
        st["x_seed"] = x_seed
        np.savez(CK, **st)
        print(f"[{CASE}] refine: conv={r.converged} steps={r.steps} fmax={r.fmax:.4f}", flush=True)
    d_seed = min(perm_rmsd(x_seed, xr, syms, n_restart=8)[0] for xr in refs)
    print(f"\n[{CASE}] === STAGE 1 SEED: {d_seed:.3f} A  (incumbent AIMNet2+Delta: "
          f"{CFG['incumbent_seed']:.3f} A) -> {'BETTER' if d_seed < CFG['incumbent_seed'] else 'worse'}"
          f"  ({time.time()-t0:.0f}s) ===\n", flush=True)
    np.savez(f"{OUT}/p11_{CASE}_seed.npz", x=x_seed, syms=np.array(syms), d_seed=d_seed)

    # ================= STAGE 2: ensemble refine + connectivity screen + rank =================
    frames = read_xyz(f"{RITS}/out_{CFG['key']}.xyz")
    stored = {}
    for s in range(5):
        f = f"{RITS}/audit_{CFG['key']}_s{s}.npz"
        d = np.load(f, allow_pickle=True)
        if "x" in d.files:
            stored[s] = (np.asarray(d["x"], float).reshape(-1), float(d["bar"]))
    rows = []
    for si, fr in enumerate(frames):
        tag = f"s{si}"
        if f"ens_{tag}" in st:
            xs_, bar = st[f"ens_{tag}"], float(st[f"ensbar_{tag}"])
        else:
            r = refine_saddle(pes, fr.reshape(-1), fmax_tol=0.01, max_steps=60,
                              hessian_recompute=5, use_analytic=False)
            xs_ = r.x
            bar = (pes.energy(xs_) - e_r) * EV if r.converged else 99.0
            st[f"ens_{tag}"], st[f"ensbar_{tag}"] = xs_, bar
            np.savez(CK, **st)
            print(f"[{tag}] refine conv={r.converged} steps={r.steps} fmax={r.fmax:.4f} "
                  f"barrier {bar:+.3f} eV ({time.time()-t0:.0f}s)", flush=True)
        d_own = (perm_rmsd(xs_, stored[si][0], syms, n_restart=8)[0] if si in stored else np.nan)
        rows.append(dict(s=si, bar=bar, d_own=float(d_own),
                         dft_bar=(stored[si][1] if si in stored else None)))

    print(f"\n[{CASE}] connectivity screen (dominant mode, free relax to fmax 0.002)", flush=True)
    for row in rows:
        si, tag = row["s"], f"s{row['s']}"
        if row["bar"] > 90:
            row["connects"] = False
            continue
        if f"conn_{tag}" in st:
            row["connects"] = bool(st[f"conn_{tag}"])
            continue
        xs_ = st[f"ens_{tag}"]
        lam, V, Q = _projected_modes(_fd_hessian(pes, xs_, 0.02), xs_)
        v = Q @ V[:, 0]
        v /= np.linalg.norm(v)
        step = 0.30 / float(np.max(np.linalg.norm(v.reshape(-1, 3), axis=1)))
        sides = []
        for sgn, nm in ((+1.0, "fwd"), (-1.0, "rev")):
            rr = fire_minimize(pes, xs_ + sgn * step * v, fmax_tol=0.002, max_iter=2000)
            core = fp(rr.x, CFG["fp"])
            made = core[2] < 2.2 and core[3] < 1.6
            intact = core[3] > 2.0 or core[2] > 2.5
            sides.append((made, intact))
            print(f"[{tag}] {nm}: core={core} made={made} intact={intact}", flush=True)
        row["connects"] = any(m for m, _ in sides) and any(i for _, i in sides)
        row["lam1"] = float(lam[0])
        st[f"conn_{tag}"] = row["connects"]
        np.savez(CK, **st)
        print(f"[{tag}] mode {lam[0]:+.4f} -> {'CONNECTS' if row['connects'] else 'REJECTED'} "
              f"({time.time()-t0:.0f}s)", flush=True)

    cands = [r for r in rows if r["connects"] and r["bar"] <= 3.0]
    champ = min(cands, key=lambda r: r["bar"]) if cands else None
    print(f"\n[{CASE}] ================ STAGE 2 VERDICT ================", flush=True)
    for r in rows:
        print(f"  s{r['s']}: NN {r['bar']:+.3f} eV  connects={r.get('connects')}  "
              f"own-landing RMSD {r['d_own']:.3f} A  (DFT "
              f"{('%+.3f' % r['dft_bar']) if r['dft_bar'] is not None else 'never converged'})",
              flush=True)
    if champ:
        print(f"[{CASE}] champion s{champ['s']} (DFT champion s{CFG['champ']}) -> "
              f"{'HIT' if champ['s'] == CFG['champ'] else 'MISS'}", flush=True)
    json.dump(dict(case=CASE, model=MODEL, d_seed=float(d_seed), d_top=float(d_top), rows=rows,
                   champion=(champ or {}).get("s"), pes_calls=pes.n_calls,
                   elapsed_s=time.time() - t0),
              open(f"{OUT}/p11_{CASE}_result.json", "w"), indent=1, default=float)
    print(f"[{CASE}] DONE {time.time()-t0:.0f}s, {pes.n_calls} surface evaluations, zero DFT",
          flush=True)
