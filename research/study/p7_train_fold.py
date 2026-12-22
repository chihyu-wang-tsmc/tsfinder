"""P7b: one leave-one-out fold — train the delta-model with the holdout reaction fully excluded.

Usage: python p7_train_fold.py <holdout: rxn4|rxn5|rxn6>
Identical to the selected p3 configuration (hs=32, 250 epochs, same guards, scale init 0.02); the
ONLY change is the training pool: every mined and P2 point whose reaction tag equals the holdout is
excluded. Pre-registered in the spec's LOO amendment. Outputs delta_fold_<holdout>.pt and
p7_<holdout>_result.json.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import sys, json, time
import numpy as np

HOLD = sys.argv[1]
assert HOLD in ("rxn4", "rxn5", "rxn6")
REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
EV = 27.2114
MINPAIR, EPOCHS, BATCH = 0.7, 250, 32

SYMS_SRC = {"rxn4": f"{REPO}/docs/results/data/rxn4_ts_rotor.npz",
            "rxn5": f"{REPO}/.scratch/rxn5/endpoints.npz",
            "rxn6": f"{REPO}/.scratch/rxn6/endpoints.npz"}
_SY = {}
def syms_for(r):
    if r not in _SY:
        _SY[r] = tuple(np.load(SYMS_SRC[r], allow_pickle=True)["syms"].tolist())
    return _SY[r]

def minpair(x):
    p = np.asarray(x, float).reshape(-1, 3)
    D = np.linalg.norm(p[:, None] - p[None, :], axis=-1)
    np.fill_diagonal(D, 9e9)
    return float(D.min())

if __name__ == "__main__":
    t0 = time.time()
    import torch
    from ase.data import atomic_numbers
    from aimnet2calc import AIMNet2Calculator
    from atomistic_foundation.model.pes_model import PESModel, build_batch
    from atomistic_foundation.model.electronic_features import FEATURE_DIM

    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calc = AIMNet2Calculator("aimnet2")

    def aimnet2_eg(r, x):
        d = {"coord": torch.tensor(np.asarray(x, float).reshape(-1, 3), dtype=torch.float64),
             "numbers": torch.tensor([atomic_numbers[s] for s in syms_for(r)], dtype=torch.long),
             "charge": torch.tensor([0.0], dtype=torch.float64)}
        o = calc(d, forces=True)
        return (float(o["energy"].detach().cpu().item()) / EV,
                -o["forces"].detach().cpu().numpy().reshape(-1) / EV)

    pts = []
    mined = np.load(f"{OUT}/mined.npz", allow_pickle=True)
    ref = np.load(f"{OUT}/aimnet2_ref.npz", allow_pickle=True)
    meta = json.loads(str(mined["train_meta"]))
    n_excl = 0
    for i, m in enumerate(meta):
        if m["rxn"] == HOLD:
            n_excl += 1
            continue
        x = np.asarray(mined[f"train_{i}_x"], float)
        if minpair(x) < MINPAIR:
            continue
        pts.append(dict(rxn=m["rxn"], x=x,
                        e=float(mined[f"train_{i}_e"]) - float(ref["train_e_ml"][i]),
                        g=np.asarray(mined[f"train_{i}_g"], float)
                          - np.asarray(ref[f"train_{i}_g_ml"], float), wt=1.0))
    p2 = np.load(f"{OUT}/p2_labels.npz", allow_pickle=True)
    rec = json.loads(str(p2["meta"]))
    cand_meta = json.loads(str(mined["cand_meta"]))
    JUNK = ("rxn6_permband", "rxn6_band.npz", "rxn6_link2", "mace_seed", "aimnet2_seed")
    for r in rec:
        if r["rxn"] == HOLD:
            n_excl += 1
            continue
        if r["tag"].startswith("path_"):
            src = cand_meta[int(r["tag"].split("_")[1])]["source"]
            if any(j in src for j in JUNK):
                continue
        i = r["i"]
        x = np.asarray(p2[f"x_{i}"], float)
        e_ml, g_ml = aimnet2_eg(r["rxn"], x)
        pts.append(dict(rxn=r["rxn"], x=x, e=float(p2[f"e_{i}"]) - e_ml,
                        g=np.asarray(p2[f"g_{i}"], float) - g_ml,
                        wt=3.0 if r["tag"].startswith("tsdisp") else 1.0))
    print(f"[fold {HOLD}] {len(pts)} training points ({n_excl} holdout points excluded)", flush=True)

    ELEMS = ("H", "C", "O", "Cl", "Si")
    A = np.array([[sum(1 for s in syms_for(p["rxn"]) if s == el) for el in ELEMS] for p in pts])
    coef, *_ = np.linalg.lstsq(A, np.array([p["e"] for p in pts]), rcond=None)
    for p, a in zip(pts, A):
        p["e"] -= float(a @ coef)
    n_emask = sum(1 for p in pts if abs(p["e"]) * EV > 0.5)
    for p in pts:
        p["ew"] = 0.0 if abs(p["e"]) * EV > 0.5 else 1.0
    print(f"[fold {HOLD}] baseline fit; {n_emask} force-only points", flush=True)

    class Ex:
        def __init__(self, p):
            n = len(syms_for(p["rxn"]))
            b = build_batch(list(syms_for(p["rxn"])), p["x"].reshape(n, 3),
                            np.zeros((n, FEATURE_DIM)))
            self.pos = torch.tensor(b.positions, dtype=torch.float64, device=DEV)
            self.ns = torch.tensor(b.node_scalars, dtype=torch.float64, device=DEV)
            self.es = torch.tensor(b.edge_src, dtype=torch.long, device=DEV)
            self.ed = torch.tensor(b.edge_dst, dtype=torch.long, device=DEV)
            self.e = torch.tensor(p["e"], dtype=torch.float64, device=DEV)
            self.f = torch.tensor(-p["g"].reshape(n, 3), dtype=torch.float64, device=DEV)
            self.wt, self.ew = float(p["wt"]), float(p["ew"])

    staged = [Ex(p) for p in pts]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(staged))
    n_val = int(0.15 * len(idx))
    va, tr = [staged[i] for i in idx[:n_val]], [staged[i] for i in idx[n_val:]]

    def ef(model, scale, ex, cg):
        pos = ex.pos.clone().requires_grad_(True)
        e = scale * model._forward(pos, ex.ns, ex.es, ex.ed)
        (grad,) = torch.autograd.grad(e, pos, create_graph=cg)
        return e, -grad

    def vrmse(model, scale):
        tot = cnt = 0.0
        for ex in va:
            _, f = ef(model, scale, ex, False)
            tot += float(((f.detach() - ex.f) ** 2).sum())
            cnt += ex.f.numel()
        return float(np.sqrt(tot / cnt))

    zero = float(np.sqrt(sum(float((ex.f ** 2).sum()) for ex in va)
                         / sum(ex.f.numel() for ex in va)))
    print(f"[fold {HOLD}] train {len(tr)} / val {len(va)}; zero-baseline {zero:.5f}", flush=True)

    torch.manual_seed(0)
    model = PESModel(hidden_scalars=32).to(DEV)
    scale = torch.nn.Parameter(torch.tensor(0.02, dtype=torch.float64, device=DEV))
    opt = torch.optim.Adam(list(model.parameters()) + [scale], lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-4)
    orng = np.random.default_rng(0)
    for epch in range(EPOCHS):
        order = orng.permutation(len(tr))
        for s0 in range(0, len(order), BATCH):
            opt.zero_grad()
            loss = torch.zeros((), dtype=torch.float64, device=DEV)
            for i in order[s0:s0 + BATCH]:
                ex = tr[i]
                e_p, f_p = ef(model, scale, ex, True)
                loss = loss + ex.wt * (50.0 * ex.ew * (e_p - ex.e) ** 2
                                       + 25.0 * ((f_p - ex.f) ** 2).mean())
            loss.backward()
            opt.step()
        sched.step()
        if epch % 50 == 49:
            print(f"[fold {HOLD}] epoch {epch+1}/{EPOCHS} val-fRMSE {vrmse(model, scale):.5f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    r = vrmse(model, scale)
    torch.save(model.state_dict(), f"{OUT}/delta_fold_{HOLD}.pt")
    json.dump(dict(holdout=HOLD, val_force_rmse=r, zero_rmse=zero, scale=float(scale), hs=32),
              open(f"{OUT}/p7_{HOLD}_result.json", "w"))
    print(f"[fold {HOLD}] FINAL val-fRMSE {r:.5f} (zero {zero:.5f}) scale={float(scale):+.4f} "
          f"DONE {time.time()-t0:.0f}s", flush=True)
