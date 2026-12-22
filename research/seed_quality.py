"""Does the "failed" ML model still propose a good DFT saddle seed?  (rxn 7, the holdout)

The reframe under test
----------------------
GATE 1 declared the family-transfer model a failure on ONE metric: it reproduced a drive-path
*barrier* only to 0.66 eV (threshold 0.3). But a TS *finder* does not need an accurate energy -- it
needs to place the atoms close enough that a DFT saddle refinement converges fast. Energy error and
geometry-seed quality are different quantities, and GATE 1 measured the wrong one for this purpose.

There is a physical reason the geometry can be good while the energy is bad: the model's energies are
per-reaction mean-shifted, so on the holdout (rxn 7, never trained on) it has NO absolute energy
reference at all -- yet a saddle search only follows FORCES to an index-1 stationary point, and the
offset is irrelevant to where that point is. So the model can be a useful proposer on a reaction
whose barrier it cannot state.

The controlled test (rxn 7 is the holdout -- a real transfer test)
------------------------------------------------------------------
Cold seed, using ONLY the endpoints (no DFT TS leaked in): linearly interpolate reactant->product,
take the highest-ML-energy image. Then TWO arms, each refined by DFT to a certified saddle, counting
real SCF solves:

  arm ML   : refine the cold seed on the ML surface first (free) -> ML-TS -> hand to DFT refine
  arm COLD : hand the raw cold seed straight to DFT refine

Primary metric: permutation-aware RMSD of each seed to the true certified rxn 7 TS -- if the ML seed
is much closer, the model is a good proposer. Confirmatory: SCF solves for each arm to reach the same
certified TS (n_neg = 1). If ML needs far fewer -- or converges where COLD does not -- the "failed"
model is a working front-end for the DFT pipeline, and GATE 1's verdict was about the wrong metric.

Nothing here uses the DFT TS geometry as an input; it is only used at the end to score how close each
arm landed. Checkpointed so the two DFT refinements survive an interruption.
"""
import sys, time, os
import numpy as np

REPO = "/home/mcc/tsml-tsmc"
sys.path.insert(0, f"{REPO}/.scratch")
FAM = f"{REPO}/.scratch/family"
EV = 27.2114
CK = f"{REPO}/.scratch/seed_quality.npz"


def load_model():
    import torch
    from atomistic_foundation.model.pes_model import PESModel
    # hs64 is the largest-capacity model on the ladder; the seed-quality question is "can the best
    # available model propose a good geometry", so use it. Runs on CPU: the model is tiny and this
    # keeps the GPU free for DFT.
    model = PESModel(hidden_scalars=64)
    model.load_state_dict(torch.load(f"{FAM}/model_hs64.pt", map_location="cpu"))
    model.eval()
    return model


def ml_barrier_check(pes, images):
    """Sanity: the ML energies along the interpolation, so the 'bad energy' claim is on the record."""
    e = np.array([pes.energy(x) for x in images])
    return (e - e[0]) * EV, int(np.argmax(e))


if __name__ == "__main__":
    t0 = time.time()
    from atomistic_foundation.saddle.ml_pes import MLPES
    from atomistic_foundation.saddle.refine import refine_saddle
    from atomistic_foundation.saddle.verify import classify_stationary_point
    from permrmsd import perm_rmsd

    ep = np.load(f"{FAM}/../rxn7v/endpoints.npz", allow_pickle=True)
    syms = tuple(ep["syms"].tolist())
    x_r, x_p = np.asarray(ep["x_react"], float).reshape(-1), np.asarray(ep["x_prod"], float).reshape(-1)
    ts = np.load(f"{REPO}/docs/results/data/rxn7v_ts_verified.npz", allow_pickle=True)
    x_true = np.asarray(ts["x"], float).reshape(-1)
    n = len(syms)
    print(f"rxn 7 (HOLDOUT): {n} atoms. true TS n_neg={int(ts['n_neg'])}", flush=True)

    # ---- cold seed from endpoints only ----
    frac = np.linspace(0, 1, 11)
    images = [(1 - a) * x_r + a * x_p for a in frac]
    model = load_model()
    mlpes = MLPES(model, syms)
    bar, k = ml_barrier_check(mlpes, images)
    x_cold = images[k]
    print(f"ML interpolation barrier profile (eV): peak {bar.max():+.2f} at image {k}/10", flush=True)
    print(f"  (recall: GATE1 called this model a FAIL on barrier accuracy -- that is not this test)",
          flush=True)

    d_cold = perm_rmsd(x_cold, x_true, syms, n_restart=8)[0]
    print(f"[seed] cold interpolation-argmax  perm-RMSD to true TS = {d_cold:.3f} A", flush=True)

    # ---- ML proposal: refine the cold seed on the ML surface (no SCF) ----
    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}
    if "x_ml_ts" in st:
        x_ml = st["x_ml_ts"]
        print(f"[ML] checkpoint ML-TS loaded", flush=True)
    else:
        r_ml = refine_saddle(mlpes, x_cold, fmax_tol=0.01, max_steps=80, hessian_recompute=None)
        x_ml = r_ml.x
        st["x_ml_ts"] = x_ml
        np.savez(CK, **st)
        print(f"[ML] saddle search on the learned surface: converged={r_ml.converged} "
              f"fmax={r_ml.fmax:.4f} steps={r_ml.steps}  ({time.time()-t0:.0f}s)", flush=True)
    d_ml = perm_rmsd(x_ml, x_true, syms, n_restart=8)[0]
    print(f"[seed] ML-proposed TS            perm-RMSD to true TS = {d_ml:.3f} A", flush=True)
    print(f"\n=== SEED QUALITY: cold {d_cold:.3f} A  ->  ML {d_ml:.3f} A "
          f"({'ML closer' if d_ml < d_cold else 'no improvement'}) ===\n", flush=True)

    # ---- DFT arms: refine each seed to a certified saddle, count SCF ----
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")

    def dft_arm(tag, x_seed):
        if f"x_dft_{tag}" in st:
            print(f"[{tag}] checkpoint loaded", flush=True)
            return st[f"x_dft_{tag}"], int(st[f"scf_{tag}"]), bool(st[f"conv_{tag}"]), int(st[f"nn_{tag}"])
        pes = CachedDFTPES(syms, cfg, be, max_cache=8192)
        r = refine_saddle(pes, x_seed, fmax_tol=0.02, max_steps=40, hessian_recompute=5,
                          use_analytic=True)
        c = classify_stationary_point(pes, r.x, fmax_tol=0.05)
        st[f"x_dft_{tag}"] = r.x; st[f"scf_{tag}"] = pes.scf_solves
        st[f"conv_{tag}"] = r.converged; st[f"nn_{tag}"] = int(c.n_negative)
        np.savez(CK, **st)
        print(f"[{tag}] DFT refine: converged={r.converged} steps={r.steps} "
              f"exact_H={r.exact_hessians} SCF_solves={pes.scf_solves} "
              f"-> n_neg={c.n_negative} fmax={c.fmax:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        del pes
        return r.x, pes.scf_solves, r.converged, int(c.n_negative)

    print("=== DFT refinement, ML seed ===", flush=True)
    x_a, scf_a, conv_a, nn_a = dft_arm("ml", x_ml)
    da = perm_rmsd(x_a, x_true, syms, n_restart=8)[0]
    print(f"[ml]   landed perm-RMSD to true TS = {da:.3f} A  (n_neg={nn_a}, conv={conv_a})", flush=True)

    print("\n=== DFT refinement, COLD seed (baseline) ===", flush=True)
    x_b, scf_b, conv_b, nn_b = dft_arm("cold", x_cold)
    db = perm_rmsd(x_b, x_true, syms, n_restart=8)[0]
    print(f"[cold] landed perm-RMSD to true TS = {db:.3f} A  (n_neg={nn_b}, conv={conv_b})", flush=True)

    # ---- verdict ----
    print("\n================ VERDICT ================", flush=True)
    print(f"seed quality:   cold {d_cold:.3f} A   ML {d_ml:.3f} A", flush=True)
    print(f"DFT SCF solves: cold {scf_b}   ML {scf_a}", flush=True)
    print(f"reached true certified TS (n_neg=1, RMSD<0.15):  "
          f"ML {'YES' if (nn_a==1 and da<0.15) else 'NO'}  "
          f"COLD {'YES' if (nn_b==1 and db<0.15) else 'NO'}", flush=True)
    good_ml = nn_a == 1 and da < 0.15
    if good_ml and (not (nn_b == 1 and db < 0.15) or scf_a < 0.7 * scf_b):
        print("--> ML seed is a WORKING DFT front-end: it reaches the certified TS"
              + (" where the cold seed does not" if not (nn_b == 1 and db < 0.15)
                 else f" in {100*scf_a/max(scf_b,1):.0f}% of the cold-seed SCF cost") + ".", flush=True)
        print("    GATE1's 'fail' was on barrier accuracy -- the wrong metric for a proposer.", flush=True)
    else:
        print("--> No seed-quality advantage demonstrated on this run. Honest negative; "
              "the model may need the data expansion after all.", flush=True)
    print(f"\nDONE {time.time()-t0:.0f}s", flush=True)
