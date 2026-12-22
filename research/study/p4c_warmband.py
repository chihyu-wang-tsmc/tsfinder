"""G5-failure diagnostic: is the corrected surface wrong, or just the cold-start search?

Fact from the probes: the TRUE certified rxn 7 TS is a near-stationary point of the corrected
surface (fmax 0.0558 Ha/A). Fact from G5: cold-start IDPP CI-NEB on the same surface converges to a
ridge 2.16 A away at +17 eV. These are compatible only if the surface HOLDS the right channel
locally but the global search never enters its basin.

Test: run the identical CI-NEB with a WARM band (IDPP reactant->trueTS->product, the true TS pinned
as the middle image's start). If the climbing image stays near the true TS (<0.5 A), the failure is
INITIALISATION, not surface accuracy -- which is precisely the case for DFT-in-the-loop progressive
search over one-shot cold proposals. If it drifts away to the same ridge, the surface itself rejects
the true channel and the delta-model failed more deeply.

This uses the true TS and therefore claims nothing about FINDING it; it is a controlled diagnostic
of the surface along the known channel.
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

if __name__ == "__main__":
    t0 = time.time()
    import torch
    from p4a_eval import CorrectedPES, SYMS_SRC, TS_FILES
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
    hs, SCALE = int(res["best_hs"]), float(res["scale"])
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

    NIMG = 11
    MID = NIMG // 2
    def idpp_chain(a, b, n):
        imgs = [Atoms(symbols=list(syms), positions=a.reshape(-1, 3))]
        imgs += [Atoms(symbols=list(syms), positions=a.reshape(-1, 3)) for _ in range(n - 2)]
        imgs += [Atoms(symbols=list(syms), positions=b.reshape(-1, 3))]
        NEB(imgs).interpolate(method="idpp")
        return [im.get_positions().reshape(-1) for im in imgs]

    half1 = idpp_chain(x_r, x_true, MID + 1)         # r ... trueTS
    half2 = idpp_chain(x_true, x_p, NIMG - MID)      # trueTS ... p
    band0 = np.array(half1 + half2[1:])
    assert band0.shape == (NIMG, x_r.size)
    print(f"warm band built: {NIMG} images through the true TS (image {MID})", flush=True)

    e_ts_corr = pes.energy(x_true)
    e_r_corr = pes.energy(x_r)
    print(f"corrected-surface energies: true TS - reactant = {(e_ts_corr-e_r_corr)*EV:+.2f} eV "
          f"(B3LYP certified: +1.29 vs its stored complex zero)", flush=True)

    # pre-scan: the corrected surface must be finite on every initial image, else FIRE will NaN
    prof = []
    for i, xi in enumerate(band0):
        ei = pes.energy(xi)
        gi = float(np.abs(pes.gradient(xi)).max())
        prof.append(ei)
        print(f"  img {i:2d}: E-Er = {(ei-e_r_corr)*EV:+8.2f} eV  |g|max {gi:8.3f}"
              f"{'  <-- true TS' if i == MID else ''}", flush=True)
    if not np.all(np.isfinite(prof)):
        bad = [i for i, e in enumerate(prof) if not np.isfinite(e)]
        print(f"!! non-finite corrected energies at images {bad}; surface breaks on the warm band. "
              f"Diagnostic verdict: the surface cannot even hold a path through the channel.", flush=True)
        sys.exit(0)

    r = cineb(pes, x_r, x_p, n_images=NIMG, fmax_tol=0.05, max_iter=1500, climb_after=150,
              initial_band=band0)
    x_seed = np.asarray(r.ts_position, float)
    if not np.all(np.isfinite(x_seed)):
        print(f"!! NEB returned non-finite coordinates (FIRE diverged) despite a finite initial "
              f"band — recording as a search-dynamics failure, not a surface verdict.", flush=True)
        sys.exit(0)
    d = perm_rmsd(x_seed, x_true, syms, n_restart=8)[0]
    bar = (r.ts_energy - pes.energy(x_r)) * EV
    np.savez(f"{OUT}/p4c_seed.npz", x_seed=x_seed, syms=np.array(syms), d_seed=d)
    print(f"\nwarm-band CI-NEB: converged={r.converged} fmax={r.fmax:.4f} iters={r.iterations} "
          f"climb={r.ts_index}", flush=True)
    print(f"  barrier estimate {bar:+.2f} eV; climbing image perm-RMSD to true TS = {d:.3f} A "
          f"(cold start gave 2.161)", flush=True)
    if d <= 0.5:
        print("--> DIAGNOSIS: the corrected surface HOLDS the true channel; the failure is the "
              "cold-start global search. One-shot proposal is the broken part -- the argument for "
              "progressive DFT-in-the-loop search.", flush=True)
    else:
        print("--> DIAGNOSIS: the surface itself rejects the true channel even when started on it; "
              "the delta correction failed more deeply than initialisation.", flush=True)
    print(f"DONE {time.time()-t0:.0f}s", flush=True)
