"""P5: the PRODUCTION search (restrained drive -> Bofill refine) on the corrected NN surface. rxn 7.

Why this should work where NEB failed -- the fix the diagnosis prescribes
-------------------------------------------------------------------------
The study's negative result was produced by CI-NEB, a search that (a) already failed on DFT in this
repo (rxn 6's IDPP-NEB divergence) and (b) is structurally hostage to its worst band segment: the
climbing image is the highest-energy interior image, so one phantom wall beats the true saddle. But
the same study proved the corrected surface is FAITHFUL along the true channel (+1.27 vs certified
+1.29 eV) and near-stationary at every certified TS. The failure is the global cold jump, not the
surface.

The pipeline that actually found all four vendor TSs on DFT never cold-jumps: a restrained drive is
a CONTINUATION method -- each point relaxes from the previous relaxed point under a bond restraint,
so the walk never leaves the physical valley it is in (the repo rule: chaining is what makes a scan
a path). Protocol copied verbatim from .scratch/rxn7v/run.py (the DFT original): drive the two
FORMING bonds O13-Si10 and C1-H18 linearly reactant->product over 13 points, K = 8.0, ring free;
argmax -> Bofill refine (FD Hessians on the NN surface -- cheap). Inputs are endpoints + atom map
only; nothing about the true TS enters the search. The true TS is used ONLY to score the seed.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch/study")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
EV = 27.2114
CK = f"{OUT}/p5abl_drive.npz"

PAIRS = [(13, 10), (1, 18)]                      # forming bonds, as the DFT original
ALL = [(13, 10), (1, 18), (1, 10), (13, 18)]
K, N = 8.0, 13


class Restrained:
    """Harmonic bond restraints over any PES (verbatim from the production rxn7v drive)."""

    def __init__(self, pes, pairs, targets, k):
        self.pes = pes
        self.idx = [(a - 1, b - 1) for a, b in pairs]
        self.t = list(targets)
        self.k = k

    def _terms(self, x):
        p = np.asarray(x, float).reshape(-1, 3)
        return [(i, j, p[i] - p[j], float(np.linalg.norm(p[i] - p[j])), t)
                for (i, j), t in zip(self.idx, self.t)]

    def energy(self, x):
        e = float(self.pes.energy(x))
        for _, _, _, d, t in self._terms(x):
            e += 0.5 * self.k * (d - t) ** 2
        return e

    def gradient(self, x):
        g = np.asarray(self.pes.gradient(x), float).copy().reshape(-1, 3)
        for i, j, v, d, t in self._terms(x):
            u = v / d
            g[i] += self.k * (d - t) * u
            g[j] -= self.k * (d - t) * u
        return g.reshape(-1)


if __name__ == "__main__":
    t0 = time.time()
    import torch
    from p4a_eval import CorrectedPES, SYMS_SRC, TS_FILES
    from aimnet2calc import AIMNet2Calculator
    from atomistic_foundation.model.pes_model import PESModel
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import refine_saddle
    from permrmsd import perm_rmsd

    res = json.load(open(f"{OUT}/p3_result.json"))
    hs, SCALE = int(res["best_hs"]), 0.0   # ABLATION: raw AIMNet2, no delta
    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PESModel(hidden_scalars=hs).to(DEV)
    model.load_state_dict(torch.load(f"{OUT}/delta_hs{hs}.pt", map_location=DEV))
    model.eval()
    calc = AIMNet2Calculator("aimnet2")

    ep = np.load(SYMS_SRC["rxn7"], allow_pickle=True)
    syms = tuple(ep["syms"].tolist())
    x_r = np.asarray(ep["x_react"], float).reshape(-1)
    x_p = np.asarray(ep["x_prod"], float).reshape(-1)
    x_true = np.asarray(np.load(TS_FILES["rxn7"], allow_pickle=True)["x"], float).reshape(-1)
    pes = CorrectedPES(calc, model, syms, DEV, scale=SCALE)
    e_r = pes.energy(x_r)
    print(f"rxn 7 HOLDOUT, corrected surface (hs={hs}, scale={SCALE:+.4f})", flush=True)

    p0, pp = x_r.reshape(-1, 3), x_p.reshape(-1, 3)
    START = [float(np.linalg.norm(p0[a-1] - p0[b-1])) for a, b in PAIRS]
    END = [float(np.linalg.norm(pp[a-1] - pp[b-1])) for a, b in PAIRS]
    rep = lambda x: {f"{a}-{b}": round(float(np.linalg.norm(
        x.reshape(-1, 3)[a-1] - x.reshape(-1, 3)[b-1])), 3) for a, b in ALL}
    print(f"drive: {N} pts, O13-Si10 {START[0]:.2f}->{END[0]:.2f}, "
          f"C1-H18 {START[1]:.2f}->{END[1]:.2f}; ring free; K={K}", flush=True)

    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}
    x = x_r.copy()
    es = []
    for n in range(N):
        f = n / (N - 1)
        tgt = [a + f * (b - a) for a, b in zip(START, END)]
        if f"x_{n}" in st:
            x = st[f"x_{n}"]
            es.append(float(st[f"e_{n}"]))
            continue
        r = fire_minimize(Restrained(pes, PAIRS, tgt, K), x, fmax_tol=0.01, max_iter=300)
        x = r.x
        e = pes.energy(x)
        es.append(e)
        st[f"x_{n}"], st[f"e_{n}"] = x, e
        np.savez(CK, **st)
        print(f"[{n:2d}] dE={(e-e_r)*EV:+.3f} eV  {rep(x)}  fmax->{r.fmax:.4f} it={r.iterations} "
              f"({time.time()-t0:.0f}s)", flush=True)

    es = np.array(es)
    top = int(np.argmax(es))
    print(f"\ndrive top: point {top}, dE={(es[top]-e_r)*EV:+.3f} eV  {rep(st[f'x_{top}'])}", flush=True)
    d_top = perm_rmsd(st[f"x_{top}"], x_true, syms, n_restart=8)[0]
    print(f"drive-top perm-RMSD to true TS: {d_top:.3f} A  (diagnostic only)", flush=True)

    # ---- Bofill refine on the NN surface (FD Hessians; analytic not available on this PES) ----
    if "x_seed" in st:
        x_seed = st["x_seed"]
        print("refine checkpoint loaded", flush=True)
    else:
        r = refine_saddle(pes, st[f"x_{top}"], fmax_tol=0.01, max_steps=40, hessian_recompute=5,
                          use_analytic=False)
        x_seed = r.x
        st["x_seed"] = x_seed
        st["seed_conv"] = r.converged
        np.savez(CK, **st)
        print(f"NN refine: converged={r.converged} steps={r.steps} exact_H={r.exact_hessians} "
              f"fmax={r.fmax:.4f} ({time.time()-t0:.0f}s)", flush=True)

    d_seed = perm_rmsd(x_seed, x_true, syms, n_restart=8)[0]
    bar = (pes.energy(x_seed) - e_r) * EV
    np.savez(f"{OUT}/p5abl_seed.npz", x_seed=x_seed, syms=np.array(syms), d_seed=d_seed)
    print(f"\n=== ABLATION (RAW AIMNET2) SEED (rxn 7) ===", flush=True)
    print(f"  NN-surface barrier estimate: {bar:+.2f} eV (certified: +1.29 vs complex zero)", flush=True)
    print(f"  SEED perm-RMSD to true TS = {d_seed:.3f} A", flush=True)
    print(f"  (NEB cold gave 2.161 A / +16.9 eV; NEB warm exploded; a good seed is <= 0.5 A)", flush=True)
    print(f"GATE G5' (pipeline search, seed <= 0.5 A): {'PASS' if d_seed <= 0.5 else 'FAIL'}", flush=True)
    print(f"DONE {time.time()-t0:.0f}s", flush=True)
