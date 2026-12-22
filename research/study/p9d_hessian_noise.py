"""P9d: where does the learned surface's curvature noise come from? (diagnostic, zero DFT)

P9c's calibration returned a nonsense floor: the reactant complex, relaxed on the NN surface to
fmax 0.0019, still shows a -0.184 Ha/A^2 projected mode -- stiffer than the reaction mode itself.
Either (a) the relaxed complex really is a saddle on this surface, (b) the FD Hessian at h = 0.01 is
reading gradient roughness rather than curvature, or (c) the delta-model is the rough part.

Three separations, all on the same geometries:
  * h-sweep (0.005 / 0.01 / 0.02 / 0.05): FD noise shrinks with larger h, real curvature does not.
  * scale = 0 (raw AIMNet2) vs the fold scale: isolates the delta-model's contribution.
  * a second geometry (the s4 landing, DFT-certified n_neg = 1) so the comparison is not
    complex-specific.

Usage: python p9d_hessian_noise.py <rxn6|rxn7>
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import sys, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch/study")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

from p9_ensemble_nn import CFG, CASE, OUT

if __name__ == "__main__":
    t0 = time.time()
    import torch
    from p4a_eval import CorrectedPES
    from aimnet2calc import AIMNet2Calculator
    from atomistic_foundation.model.pes_model import PESModel
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import _projected_modes
    from atomistic_foundation.saddle.verify import _fd_hessian

    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PESModel(hidden_scalars=32).to(DEV)
    model.load_state_dict(torch.load(CFG["model"], map_location=DEV))
    model.eval()
    calc = AIMNet2Calculator("aimnet2")

    ep = np.load(CFG["ep"], allow_pickle=True)
    syms = tuple(ep["syms"].tolist())
    x_r = np.asarray(ep["x_react"], float).reshape(-1)
    st = dict(np.load(f"{OUT}/p9_{CASE}.npz", allow_pickle=True))
    x_champ_dft = np.asarray(np.load(CFG["champ"], allow_pickle=True)["x"], float).reshape(-1)

    for scale, name in ((CFG["scale"], "corrected"), (0.0, "raw AIMNet2")):
        pes = CorrectedPES(calc, model, syms, DEV, scale=scale)
        r = fire_minimize(pes, x_r, fmax_tol=0.002, max_iter=2000)
        geoms = [("relaxed reactant", r.x),
                 ("NN s4 landing", st["x_s4"]),
                 ("DFT champion s4", x_champ_dft)]
        print(f"\n===== surface: {name} (scale={scale:+.5f}) — reactant relax fmax "
              f"{r.fmax:.4f}, {r.iterations} it =====", flush=True)
        for gname, x in geoms:
            fmax = float(np.abs(np.asarray(pes.gradient(x)).reshape(-1, 3)).max())
            line = []
            for h in (0.005, 0.01, 0.02, 0.05):
                lam = _projected_modes(_fd_hessian(pes, x, h), x)[0]
                line.append(f"h={h}: {np.round(lam[:3], 4)} n<-1e-3={int((lam < -1e-3).sum())}")
            print(f"  [{gname}] fmax={fmax:.4f}", flush=True)
            for l in line:
                print(f"      {l}", flush=True)
    print(f"\nDONE {time.time()-t0:.0f}s", flush=True)
