"""Connectivity check for the verified TSs — the gap in the pipeline until now.

`n_negative == 1` proves a geometry IS a first-order saddle. It does NOT prove the saddle connects
the reactant and product we intend: its reaction path could descend to some other isomer or
conformer entirely. Everything we had was circumstantial -- geometry intermediate between the
endpoints, eigenvector concentrated on the reacting atoms, forward-minus-reverse barrier equal to the
reaction energy. All suggestive; none of it proof. (The last one only shows the TS lies energetically
between the endpoints, not that a path reaches them.)

Standard tool: IRC. Cheap sufficient version used here -- displace along the reaction mode's
eigenvector by +/-delta and minimise. If one direction relaxes to the reactant and the other to the
product, the saddle connects them.

Falsifiable: if a side lands somewhere with neither fingerprint, the TS does NOT connect our
endpoints and the claim must be narrowed, not the test.
"""
import os
import sys
import time
import numpy as np
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from ts_finder.method.parallel import make_gradient_map
from atomistic_foundation.saddle.dft_pes import CachedDFTPES
from atomistic_foundation.saddle.minimize import fire_minimize
from atomistic_foundation.saddle.refine import _projected_modes
from atomistic_foundation.saddle.verify import _fd_hessian

# per reaction: TS file, the four mapped bonds, and the endpoint distance fingerprints
# (order: [break1, break2, form1, form2]) taken from the committed result docs.
CASES = {
    "rxn4": dict(
        ts="/home/mcc/tsml-tsmc/docs/results/data/rxn4_ts_rotor.npz",
        pairs=[(5, 24), (6, 10), (5, 6), (24, 10)],
        labels=["O5-H24", "Si6-C10", "O5-Si6", "H24-C10"],
        reactant=[0.961, 1.856, 3.797, 3.654],
        product=[2.419, 3.982, 1.603, 1.088],
    ),
    "rxn5": dict(
        ts="/home/mcc/tsml-tsmc/docs/results/data/rxn5_ts_verified.npz",
        pairs=[(9, 14), (1, 6), (9, 6), (1, 14)],
        labels=["O9-H14", "C1-Si6", "O9-Si6", "C1-H14"],
        reactant=[0.963, 1.876, 3.830, 4.117],
        product=[5.908, 4.794, 1.603, 1.088],
    ),
}


def fingerprint(x, pairs):
    p = x.reshape(-1, 3)
    return np.array([float(np.linalg.norm(p[a - 1] - p[b - 1])) for a, b in pairs])


def classify(fp, case):
    """Which endpoint does this fingerprint match? Uses relative agreement so long distances
    (which are floppy) do not dominate a plain Euclidean comparison."""
    out = {}
    for name in ("reactant", "product"):
        ref = np.array(case[name])
        out[name] = float(np.max(np.abs(fp - ref) / np.maximum(ref, 1.0)))
    best = min(out, key=out.get)
    # A "closest match" is not a match. Reaction 5 landed 53% off the reactant and this function
    # still called it REACTANT, nearly masking a pentacoordinate intermediate. Require the match to
    # actually be good; otherwise report that it is NEITHER endpoint.
    if out[best] > 0.25:
        return "neither", out
    return best, out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "rxn5"
    case = CASES[which]
    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    t0 = time.time()

    d = np.load(case["ts"], allow_pickle=True)
    syms = tuple(d["syms"].tolist())
    x_ts = d["x"]
    pes = CachedDFTPES(syms, cfg, be, max_cache=8192)
    # 2 workers, not 4: the reaction-6 drive is using the GPU concurrently and each process holds
    # its own memory pool.
    gmap = make_gradient_map(syms, cfg, "gpu", workers=2)

    fp_ts = fingerprint(x_ts, case["pairs"])
    print(f"{which}: TS fingerprint  " +
          "  ".join(f"{l}={v:.3f}" for l, v in zip(case["labels"], fp_ts)), flush=True)
    print(f"   reactant ref     " +
          "  ".join(f"{l}={v:.3f}" for l, v in zip(case["labels"], case["reactant"])), flush=True)
    print(f"   product  ref     " +
          "  ".join(f"{l}={v:.3f}" for l, v in zip(case["labels"], case["product"])), flush=True)

    CK = f"/home/mcc/tsml-tsmc/.scratch/irc_{which}.npz"
    saved = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}

    if "v" in saved:
        v, lam0 = saved["v"], float(saved["lam0"])
        print(f"\nreaction mode {lam0:+.4f} (checkpoint)", flush=True)
    else:
        H = _fd_hessian(pes, x_ts, 0.01, gradient_map=gmap)
        lam, V, Q = _projected_modes(H, x_ts)
        v = Q @ V[:, 0]
        v = v / np.linalg.norm(v)
        lam0 = float(lam[0])
        saved["v"] = v; saved["lam0"] = lam0
        np.savez(CK, **saved)
        print(f"\nreaction mode {lam0:+.4f}, n_neg={int((lam < -1e-3).sum())} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # scale so the largest single-atom displacement is 0.25 A
    step = 0.25 / float(np.max(np.linalg.norm(v.reshape(-1, 3), axis=1)))
    verdicts = {}
    for sign, tag in ((+1.0, "forward"), (-1.0, "reverse")):
        key = f"x_{tag}"
        if key in saved:
            xr = saved[key]
            print(f"\n{tag}: (checkpoint)", flush=True)
        else:
            r = fire_minimize(pes, x_ts + sign * step * v, fmax_tol=0.01, max_iter=400)
            xr = r.x
            saved[key] = xr
            np.savez(CK, **saved)
            print(f"\n{tag}: fmax->{r.fmax:.4f} ({'CONV' if r.converged else 'NOT CONV'}) "
                  f"it={r.iterations} ({time.time()-t0:.0f}s)", flush=True)
        fp = fingerprint(xr, case["pairs"])
        best, errs = classify(fp, case)
        print(f"  " + "  ".join(f"{l}={val:.3f}" for l, val in zip(case["labels"], fp)), flush=True)
        print(f"  -> matches {best.upper()} (max rel. dev: reactant {errs['reactant']:.2f}, "
              f"product {errs['product']:.2f})", flush=True)
        verdicts[tag] = best

    ok = {verdicts["forward"], verdicts["reverse"]} == {"reactant", "product"}
    if ok:
        msg = "CONNECTED — the saddle links our reactant and product"
    else:
        msg = (f"NOT CONNECTED as intended "
               f"(forward->{verdicts['forward']}, reverse->{verdicts['reverse']})")
    print(f"\nVERDICT: {msg}", flush=True)
    print(f"TOTAL {time.time()-t0:.0f}s", flush=True)
