"""P1: AIMNet2 reference (E, F) for every mined point -> residual targets for the delta-model.

Runs in a torch-only process (no cupy). Direct AIMNet2Calculator API (ASE wrapper caches stale
results -- measured). Output per split: e_ml (Ha), g_ml (Ha/A) aligned with mined.npz ordering, plus
the residuals e_res = e_dft - e_ml, g_res = g_dft - g_ml for the labelled splits.

Also fits the least-squares ATOMIC-ENERGY baseline for e_res across the training split (elements
H,C,O,Cl,Si) -- the composition-transferable offset (a per-reaction mean shift cannot transfer to
the holdout; this can). Baseline coefficients are saved and REPORTED; forces are offset-free.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import json, time
import numpy as np

REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
EV = 27.2114

REFSYMS = {}
def syms_for(rxn):
    if rxn not in REFSYMS:
        if rxn == "rxn4":
            d = np.load(f"{REPO}/docs/results/data/rxn4_ts_rotor.npz", allow_pickle=True)
        else:
            ep = {"rxn5": "rxn5", "rxn6": "rxn6", "rxn7": "rxn7v"}[rxn]
            d = np.load(f"{REPO}/.scratch/{ep}/endpoints.npz", allow_pickle=True)
        REFSYMS[rxn] = tuple(d["syms"].tolist())
    return REFSYMS[rxn]


if __name__ == "__main__":
    t0 = time.time()
    import torch
    from ase.data import atomic_numbers
    from aimnet2calc import AIMNet2Calculator
    calc = AIMNet2Calculator("aimnet2")

    mined = np.load(f"{OUT}/mined.npz", allow_pickle=True)
    out = {}
    for prefix in ("train", "test7", "cand", "cand7"):
        meta = json.loads(str(mined[f"{prefix}_meta"]))
        n = len(meta)
        e_ml = np.zeros(n)
        g_ml = []
        for i, m in enumerate(meta):
            syms = syms_for(m["rxn"])
            x = np.asarray(mined[f"{prefix}_{i}_x"], float).reshape(-1, 3)
            d = {"coord": torch.tensor(x, dtype=torch.float64),
                 "numbers": torch.tensor([atomic_numbers[s] for s in syms], dtype=torch.long),
                 "charge": torch.tensor([0.0], dtype=torch.float64)}
            o = calc(d, forces=True)
            e_ml[i] = float(o["energy"].detach().cpu().item()) / EV
            g_ml.append(-o["forces"].detach().cpu().numpy().reshape(-1) / EV)   # gradient
            if (i + 1) % 200 == 0:
                print(f"  [{prefix}] {i+1}/{n} ({time.time()-t0:.0f}s)", flush=True)
        out[f"{prefix}_e_ml"] = e_ml
        for i, g in enumerate(g_ml):
            out[f"{prefix}_{i}_g_ml"] = g
        print(f"[{prefix}] {n} points done ({time.time()-t0:.0f}s)", flush=True)

    # ---- residuals + atomic baseline on the training split ----
    meta = json.loads(str(mined["train_meta"]))
    n = len(meta)
    e_res = np.array([float(mined[f"train_{i}_e"]) for i in range(n)]) - out["train_e_ml"]
    ELEMS = ("H", "C", "O", "Cl", "Si")
    A = np.zeros((n, len(ELEMS)))
    for i, m in enumerate(meta):
        syms = syms_for(m["rxn"])
        for j, el in enumerate(ELEMS):
            A[i, j] = sum(1 for s in syms if s == el)
    coef, *_ = np.linalg.lstsq(A, e_res, rcond=None)
    e_res_c = e_res - A @ coef
    print(f"\natomic baseline (Ha): " + ", ".join(f"{el}={c:+.4f}" for el, c in zip(ELEMS, coef)),
          flush=True)
    print(f"residual energy spread: raw {e_res.std()*EV:.3f} eV -> baselined {e_res_c.std()*EV:.3f} eV",
          flush=True)
    g_res_rms = np.sqrt(np.mean([np.mean((np.asarray(mined[f'train_{i}_g'], float)
                                          - out[f'train_{i}_g_ml'])**2) for i in range(n)]))
    print(f"residual force RMS over training split: {g_res_rms:.4f} Ha/A "
          f"(this is what the delta-model must learn; raw-AIMNet2 error scale)", flush=True)

    out["baseline_elems"] = np.array(ELEMS)
    out["baseline_coef"] = coef
    np.savez(f"{OUT}/aimnet2_ref.npz", **out)
    print(f"\nwrote {OUT}/aimnet2_ref.npz  DONE {time.time()-t0:.0f}s", flush=True)
