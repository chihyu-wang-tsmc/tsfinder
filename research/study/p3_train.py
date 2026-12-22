"""P3: train the delta-model (target = B3LYP - AIMNet2) and test gate G2.

Torch-only process. Steps:
  1. AIMNet2 inference on P2's new labels (the P1 pass predates them).
  2. Assemble the residual dataset: mined gate0 points (minus the 25 nuclear-overlap artifacts,
     min-pair < 0.7 A, reported) + P2 TS-region and path points. Atomic-energy baseline refitted on
     the FULL training set (composition-transferable; per-element, 5 coefficients).
  3. Capacity ladder hidden_scalars in {32, 64, 128} on the repo's equivariant PESModel, selected on
     held-in validation force-RMSE only. TS-region points (tsdisp) upweighted x3 in the loss.
  4. Gate G2: val force-RMSE <= 0.01 Ha/A. Reported either way.

Loss follows gate1_gpu (50*dE^2 + 25*mean(dF^2), Adam 3e-3, cosine): only the TARGET changed --
that is the study's point. The direct model failed at 0.36 RMSE-equivalent on the full surface; the
residual's median magnitude is 0.005 Ha/A.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import json, time
import numpy as np

REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
EV = 27.2114
MINPAIR = 0.7
EPOCHS, BATCH = 250, 32

SYMS_SRC = {
    "rxn4": f"{REPO}/docs/results/data/rxn4_ts_rotor.npz",
    "rxn5": f"{REPO}/.scratch/rxn5/endpoints.npz",
    "rxn6": f"{REPO}/.scratch/rxn6/endpoints.npz",
    "rxn7": f"{REPO}/.scratch/rxn7v/endpoints.npz",
}
_SY = {}
def syms_for(rxn):
    if rxn not in _SY:
        _SY[rxn] = tuple(np.load(SYMS_SRC[rxn], allow_pickle=True)["syms"].tolist())
    return _SY[rxn]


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

    def aimnet2_eg(rxn, x):
        d = {"coord": torch.tensor(np.asarray(x, float).reshape(-1, 3), dtype=torch.float64),
             "numbers": torch.tensor([atomic_numbers[s] for s in syms_for(rxn)], dtype=torch.long),
             "charge": torch.tensor([0.0], dtype=torch.float64)}
        o = calc(d, forces=True)
        return (float(o["energy"].detach().cpu().item()) / EV,
                -o["forces"].detach().cpu().numpy().reshape(-1) / EV)

    # ---- assemble residual points: (rxn, x, e_res, g_res, wt) ----
    pts = []
    mined = np.load(f"{OUT}/mined.npz", allow_pickle=True)
    ref = np.load(f"{OUT}/aimnet2_ref.npz", allow_pickle=True)
    meta = json.loads(str(mined["train_meta"]))
    dropped = 0
    for i, m in enumerate(meta):
        x = np.asarray(mined[f"train_{i}_x"], float)
        if minpair(x) < MINPAIR:
            dropped += 1
            continue
        pts.append(dict(rxn=m["rxn"], x=x,
                        e=float(mined[f"train_{i}_e"]) - float(ref["train_e_ml"][i]),
                        g=np.asarray(mined[f"train_{i}_g"], float)
                          - np.asarray(ref[f"train_{i}_g_ml"], float),
                        wt=1.0))
    print(f"mined: {len(pts)} kept, {dropped} nuclear-overlap points dropped (min-pair < {MINPAIR} A)",
          flush=True)

    p2 = np.load(f"{OUT}/p2_labels.npz", allow_pickle=True)
    rec = json.loads(str(p2["meta"]))
    # mirror P2's amendment: drop any already-labelled path points that came from the failed-method
    # bands (rxn6_permband/rxn6_band/rxn6_link2) -- drifting-fragment geometries off any physical path
    cand_meta = json.loads(str(mined["cand_meta"]))
    # mace_seed/aimnet2_seed are SEARCH ARTIFACTS the miner swept in by composition match --
    # mace_seed.npz is the exploded MACE band geometry (fragments at 23.6 A; its DFT label sits
    # +259 eV above the basin and single-handedly produced the 7.4 eV residual-energy std).
    JUNK = ("rxn6_permband", "rxn6_band.npz", "rxn6_link2", "mace_seed", "aimnet2_seed")
    def is_junk(r):
        if not r["tag"].startswith("path_"):
            return False
        src = cand_meta[int(r["tag"].split("_")[1])]["source"]
        return any(j in src for j in JUNK)
    n0 = len(rec)
    rec = [r for r in rec if not is_junk(r)]
    if len(rec) < n0:
        print(f"P2 assembly: dropped {n0-len(rec)} failed-method band labels (reported)", flush=True)
    for r in rec:
        i = r["i"]
        x = np.asarray(p2[f"x_{i}"], float)
        e_ml, g_ml = aimnet2_eg(r["rxn"], x)
        pts.append(dict(rxn=r["rxn"], x=x,
                        e=float(p2[f"e_{i}"]) - e_ml,
                        g=np.asarray(p2[f"g_{i}"], float) - g_ml,
                        wt=3.0 if r["tag"].startswith("tsdisp") else 1.0))
    print(f"+P2: {len(rec)} new points (tsdisp upweighted x3). total {len(pts)} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # ---- residual-outlier guard (reported): points where AIMNet2 is catastrophically OOD ----
    # A delta-model needs a SMOOTH residual; points with force residuals ~10x the p95 (0.012) are
    # AIMNet2 failure modes (fragment-separated or otherwise far-OOD geometries), and keeping them
    # destabilises training exactly as the nuclear-overlap points would. Threshold pre-set to
    # 0.15 Ha/A, not tuned on results.
    n0 = len(pts)
    kept = []
    for p in pts:
        if np.sqrt(np.mean(p["g"] ** 2)) > 0.15:
            continue
        kept.append(p)
    if len(kept) < n0:
        print(f"residual-outlier guard: dropped {n0-len(kept)} AIMNet2-OOD points "
              f"(force residual RMS > 0.15 Ha/A); {len(kept)} remain", flush=True)
    pts = kept

    # ---- atomic-energy baseline (composition-transferable) ----
    ELEMS = ("H", "C", "O", "Cl", "Si")
    A = np.array([[sum(1 for s in syms_for(p["rxn"]) if s == el) for el in ELEMS] for p in pts])
    e_all = np.array([p["e"] for p in pts])
    coef, *_ = np.linalg.lstsq(A, e_all, rcond=None)
    for p, a in zip(pts, A):
        p["e"] -= float(a @ coef)
    print(f"atomic baseline (Ha): " + ", ".join(f"{el}={c:+.4f}" for el, c in zip(ELEMS, coef))
          + f"; residual E std {np.std([p['e'] for p in pts])*EV:.3f} eV", flush=True)
    np.save(f"{OUT}/baseline_coef.npy", coef)

    # energy-channel guard (belt over the source filters): a point whose baselined energy residual
    # exceeds 0.5 eV contributes FORCES ONLY (ew=0). AIMNet2's energy can drift eV-scale on
    # fragment-separated geometries while its forces stay locally fine; such points are valid force
    # data and poisonous energy data. Reported, not silent.
    n_emask = 0
    for p in pts:
        p["ew"] = 1.0
        if abs(p["e"]) * EV > 0.5:
            p["ew"] = 0.0
            n_emask += 1
    if n_emask:
        print(f"energy-channel guard: {n_emask} points contribute forces only "
              f"(|e_res| > 0.5 eV)", flush=True)

    # ---- stage on device ----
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
            self.wt = float(p["wt"])
            self.ew = float(p.get("ew", 1.0))

    staged = [Ex(p) for p in pts]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(staged))
    n_val = int(0.15 * len(idx))
    va, tr = [staged[i] for i in idx[:n_val]], [staged[i] for i in idx[n_val:]]
    print(f"train {len(tr)} / val {len(va)} on {DEV}", flush=True)

    # Learnable global output scale, initialised SMALL (0.02). The network's fresh-init output is
    # sized for full-surface energies (O(0.1 Ha)); the residual target is 20-50x smaller, so an
    # unscaled model starts out injecting forces ~10x larger than the residual it must learn
    # (measured: val-fRMSE 0.19 at epoch 25 vs ~0.01-0.02 for predicting zero). With s0=0.02 the
    # model starts at "approximately zero correction" and learns upward -- the standard residual-
    # learning initialisation, arrived at here by measurement rather than habit.
    def ef(model, scale, ex, create_graph):
        pos = ex.pos.clone().requires_grad_(True)
        e = scale * model._forward(pos, ex.ns, ex.es, ex.ed)
        (grad,) = torch.autograd.grad(e, pos, create_graph=create_graph)
        return e, -grad

    def val_force_rmse(model, scale):
        tot = cnt = 0.0
        for ex in va:
            _, f = ef(model, scale, ex, create_graph=False)
            tot += float(((f.detach() - ex.f) ** 2).sum())
            cnt += ex.f.numel()
        return float(np.sqrt(tot / cnt))

    # zero-prediction baseline: what the corrected surface already achieves with NO delta-model.
    # The ladder must beat this to earn its keep; reported so the comparison is explicit.
    zero_rmse = float(np.sqrt(sum(float((ex.f ** 2).sum()) for ex in va)
                              / sum(ex.f.numel() for ex in va)))
    print(f"zero-prediction val-fRMSE (raw AIMNet2): {zero_rmse:.5f} Ha/A", flush=True)

    results, scales = {}, {}
    for hs in (32, 64, 128):
        torch.manual_seed(0)
        model = PESModel(hidden_scalars=hs).to(DEV)
        scale = torch.nn.Parameter(torch.tensor(0.02, dtype=torch.float64, device=DEV))
        opt = torch.optim.Adam(list(model.parameters()) + [scale], lr=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-4)
        orng = np.random.default_rng(0)
        for ep in range(EPOCHS):
            order = orng.permutation(len(tr))
            for s0 in range(0, len(order), BATCH):
                opt.zero_grad()
                loss = torch.zeros((), dtype=torch.float64, device=DEV)
                for i in order[s0:s0 + BATCH]:
                    ex = tr[i]
                    e_p, f_p = ef(model, scale, ex, create_graph=True)
                    loss = loss + ex.wt * (50.0 * ex.ew * (e_p - ex.e) ** 2
                                           + 25.0 * ((f_p - ex.f) ** 2).mean())
                loss.backward()
                opt.step()
            sched.step()
            if ep % 25 == 24:
                print(f"  hs={hs} epoch {ep+1}/{EPOCHS} val-fRMSE "
                      f"{val_force_rmse(model, scale):.5f} scale={float(scale):+.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        r = val_force_rmse(model, scale)
        results[hs], scales[hs] = r, float(scale)
        torch.save(model.state_dict(), f"{OUT}/delta_hs{hs}.pt")
        print(f"hs={hs}: val force-RMSE {r:.5f} Ha/A scale={float(scale):+.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    best = min(results, key=results.get)
    print(f"\nselected hs={best} (val force-RMSE {results[best]:.5f}; "
          f"zero-prediction {zero_rmse:.5f})", flush=True)
    print(f"GATE G2 (<= 0.01 Ha/A): {'PASS' if results[best] <= 0.01 else 'FAIL'}", flush=True)
    with open(f"{OUT}/p3_result.json", "w") as f:
        json.dump(dict(best_hs=best, val_force_rmse=results[best], scale=scales[best],
                       zero_rmse=zero_rmse, ladder={str(k): v for k, v in results.items()},
                       scales={str(k): v for k, v in scales.items()}), f)
    print(f"DONE {time.time()-t0:.0f}s", flush=True)
