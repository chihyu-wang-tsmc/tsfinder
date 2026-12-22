"""P4a: gates G3 (held-in probe), G4 (transfer probe), G5 (holdout seed). Torch-only process.

The corrected surface is E(x) = E_AIMNet2(x) + E_delta(x) (+ atomic baseline, irrelevant to forces).
  G3: |corrected force| at the rxn 4/5/6 certified TSs < 0.01 Ha/A   (they are near training data)
  G4: |corrected force| at the rxn 7 certified TS < 0.057 (raw AIMNet2)  -- the TRANSFER claim.
      No rxn 7 labels are used: at a certified stationary point the true force is zero, so the
      model's own force magnitude IS its error.
  G5: CI-NEB between rxn 7's endpoints on the corrected surface (IDPP band, cold start, nothing
      leaked): climbing image within 0.5 A (perm-RMSD) of the true certified TS.
      Raw AIMNet2 gave 1.888 A / wrong channel; this is the study's decisive experiment.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
EV = 27.2114

SYMS_SRC = {
    "rxn4": f"{REPO}/docs/results/data/rxn4_ts_rotor.npz",
    "rxn5": f"{REPO}/.scratch/rxn5/endpoints.npz",
    "rxn6": f"{REPO}/.scratch/rxn6/endpoints.npz",
    "rxn7": f"{REPO}/.scratch/rxn7v/endpoints.npz",
}
TS_FILES = {
    "rxn4": f"{REPO}/docs/results/data/rxn4_ts_s0_corrected.npz",
    "rxn5": f"{REPO}/docs/results/data/rxn5_ts_s2_corrected.npz",
    "rxn6": f"{REPO}/.scratch/rits/audit_rxn_ring6_elim_33_s4.npz",
    "rxn7": f"{REPO}/docs/results/data/rxn7v_ts_verified.npz",
}
RAW_AT_TS = {"rxn4": 0.0413, "rxn5": 0.0794, "rxn6": 0.0224, "rxn7": 0.0566}   # measured probes


class CorrectedPES:
    """AIMNet2 + scale*delta-model, PES protocol in Ha / Ha/A, one-geometry cache."""

    def __init__(self, calc, model, syms, dev, scale=1.0):
        import torch
        from ase.data import atomic_numbers
        from atomistic_foundation.model.pes_model import build_batch
        from atomistic_foundation.model.electronic_features import FEATURE_DIM
        self.torch, self.calc, self.model, self.dev = torch, calc, model, dev
        self.scale = float(scale)
        self.syms = list(syms)
        self.nums = torch.tensor([atomic_numbers[s] for s in syms], dtype=torch.long)
        self.q = torch.tensor([0.0], dtype=torch.float64)
        self._bb, self._FD = build_batch, FEATURE_DIM
        self._key = self._e = self._g = None

    def _eval(self, x):
        key = np.asarray(x, float).tobytes()
        if key == self._key:
            return
        t = self.torch
        pos = np.asarray(x, float).reshape(-1, 3)
        o = self.calc({"coord": t.tensor(pos, dtype=t.float64), "numbers": self.nums,
                       "charge": self.q}, forces=True)
        e = float(o["energy"].detach().cpu().item()) / EV
        g = -o["forces"].detach().cpu().numpy().reshape(-1) / EV
        b = self._bb(self.syms, pos, np.zeros((len(self.syms), self._FD)))
        p = t.tensor(b.positions, dtype=t.float64, device=self.dev).requires_grad_(True)
        ns = t.tensor(b.node_scalars, dtype=t.float64, device=self.dev)
        es = t.tensor(b.edge_src, dtype=t.long, device=self.dev)
        ed = t.tensor(b.edge_dst, dtype=t.long, device=self.dev)
        ed_e = self.model._forward(p, ns, es, ed)
        (gd,) = t.autograd.grad(ed_e, p)
        self._e = e + self.scale * float(ed_e.detach().cpu().item())
        self._g = g + self.scale * gd.detach().cpu().numpy().reshape(-1)
        self._key = key

    def energy(self, x):
        self._eval(x); return self._e

    def gradient(self, x):
        self._eval(x); return self._g.copy()


def fmax_of(g):
    return float(np.linalg.norm(np.asarray(g).reshape(-1, 3), axis=1).max())


if __name__ == "__main__":
    t0 = time.time()
    import torch
    from aimnet2calc import AIMNet2Calculator
    from atomistic_foundation.model.pes_model import PESModel
    from atomistic_foundation.saddle.neb import cineb
    from permrmsd import perm_rmsd
    from ase import Atoms
    try:
        from ase.mep import NEB
    except Exception:
        from ase.neb import NEB

    res = json.load(open(f"{OUT}/p3_result.json"))
    hs = int(res["best_hs"])
    SCALE = float(res.get("scale", 1.0))
    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PESModel(hidden_scalars=hs).to(DEV)
    model.load_state_dict(torch.load(f"{OUT}/delta_hs{hs}.pt", map_location=DEV))
    model.eval()
    calc = AIMNet2Calculator("aimnet2")
    print(f"delta model hs={hs} scale={SCALE:+.4f} (val fRMSE {res['val_force_rmse']:.5f}) "
          f"+ AIMNet2 on {DEV}", flush=True)

    # ---- G3 / G4 probes ----
    print(f"\n{'rxn':6} {'raw AIMNet2':>12} {'corrected':>12}  (fmax at certified TS, Ha/A)", flush=True)
    corr = {}
    for rxn in ("rxn4", "rxn5", "rxn6", "rxn7"):
        syms = tuple(np.load(SYMS_SRC[rxn], allow_pickle=True)["syms"].tolist())
        x_ts = np.asarray(np.load(TS_FILES[rxn], allow_pickle=True)["x"], float).reshape(-1)
        pes = CorrectedPES(calc, model, syms, DEV, scale=SCALE)
        corr[rxn] = fmax_of(pes.gradient(x_ts))
        print(f"{rxn:6} {RAW_AT_TS[rxn]:12.4f} {corr[rxn]:12.4f}", flush=True)
    g3 = all(corr[r] < 0.01 for r in ("rxn4", "rxn5", "rxn6"))
    g4 = corr["rxn7"] < RAW_AT_TS["rxn7"]
    print(f"GATE G3 (held-in < 0.01): {'PASS' if g3 else 'FAIL'}", flush=True)
    print(f"GATE G4 (transfer, rxn7 < 0.057): {'PASS' if g4 else 'FAIL'} "
          f"({corr['rxn7']:.4f} vs raw 0.0566)", flush=True)

    # ---- G5: corrected-surface CI-NEB on the holdout ----
    ep = np.load(SYMS_SRC["rxn7"], allow_pickle=True)
    syms7 = tuple(ep["syms"].tolist())
    x_r = np.asarray(ep["x_react"], float).reshape(-1)
    x_p = np.asarray(ep["x_prod"], float).reshape(-1)
    x_true = np.asarray(np.load(TS_FILES["rxn7"], allow_pickle=True)["x"], float).reshape(-1)
    NIMG = 11
    imgs = [Atoms(symbols=list(syms7), positions=x_r.reshape(-1, 3))]
    imgs += [Atoms(symbols=list(syms7), positions=x_r.reshape(-1, 3)) for _ in range(NIMG - 2)]
    imgs += [Atoms(symbols=list(syms7), positions=x_p.reshape(-1, 3))]
    NEB(imgs).interpolate(method="idpp")
    band0 = np.array([im.get_positions().reshape(-1) for im in imgs])
    pes7 = CorrectedPES(calc, model, syms7, DEV, scale=SCALE)
    print(f"\nCI-NEB on the CORRECTED surface (rxn 7, cold start, {NIMG} images)...", flush=True)
    r = cineb(pes7, x_r, x_p, n_images=NIMG, fmax_tol=0.05, max_iter=1500, climb_after=150,
              initial_band=band0)
    x_seed = np.asarray(r.ts_position, float)
    d_seed = perm_rmsd(x_seed, x_true, syms7, n_restart=8)[0]
    bar = (r.ts_energy - pes7.energy(x_r)) * EV
    np.savez(f"{OUT}/p4_seed.npz", x_seed=x_seed, syms=np.array(syms7), d_seed=d_seed,
             converged=r.converged, fmax=r.fmax)
    print(f"  converged={r.converged} fmax={r.fmax:.4f} iters={r.iterations} climb={r.ts_index}",
          flush=True)
    print(f"  corrected-surface barrier estimate: {bar:+.2f} eV (true certified: +1.229 vs separated)",
          flush=True)
    print(f"  SEED perm-RMSD to true TS = {d_seed:.3f} A  (raw AIMNet2: 1.888; toy: 1.72)", flush=True)
    print(f"GATE G5 (seed <= 0.5 A): {'PASS' if d_seed <= 0.5 else 'FAIL'}", flush=True)
    json.dump(dict(corr=corr, g3=g3, g4=g4, d_seed=d_seed, bar=bar,
                   neb_converged=bool(r.converged)), open(f"{OUT}/p4a_result.json", "w"))
    print(f"DONE {time.time()-t0:.0f}s", flush=True)
