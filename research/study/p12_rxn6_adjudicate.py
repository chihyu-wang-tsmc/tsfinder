"""P12a: is rxn 6's s0 a REACTION mode or a conformer mode? (cupy process)

The packaged pipeline says s0 connects; the 2026-07-28 audit said it does not. Both agree it is the
same index-1 stationary point (0.046 A apart, mode -0.0116 vs -0.01242). Before paying for a tight
IRC relaxation, ask the cheap question that discriminates the two readings directly:

    what does the reaction mode actually MOVE?

At a genuine four-centre transition state the single negative mode drives the four mapped bonds --
two lengthening, two shortening. At a conformer-rearrangement saddle it moves spectator groups and
leaves the reacting bonds essentially alone. That is a property of the eigenvector, needs no
relaxation, and costs one analytic Hessian per geometry.

Reported for s0 (the disputed one) and s4 (the published champion) so the two are comparable.
"""
import sys, json, time
import numpy as np

sys.path.insert(0, "/home/mcc/tsml-tsmc")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
RITS = f"{REPO}/.scratch/rits"
DEMO = ("/tmp/claude-1000001/-home-mcc-tsml-tsmc/5090f3f4-8af2-4992-b7e5-ca70627f054f/"
        "scratchpad/demo/rxn_ring6_elim_33")
EV = 27.2114
PAIRS = [(5, 27), (6, 17), (5, 6), (17, 27)]        # b1, b2, f1, f2
LABEL = ["O5-H27 (break)", "Si6-Cl17 (break)", "O5-Si6 (form)", "Cl17-H27 (form)"]


def bond_derivatives(x, v, h=0.02):
    """d(bond length)/d(step along the mode), central difference. Sign-free magnitudes matter most."""
    def d(xx):
        p = np.asarray(xx, float).reshape(-1, 3)
        return np.array([np.linalg.norm(p[a - 1] - p[b - 1]) for a, b in PAIRS])
    return (d(x + h * v) - d(x - h * v)) / (2 * h)


if __name__ == "__main__":
    t0 = time.time()
    from tsfind.geometry import read_xyz
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.refine import _projected_modes

    syms, x_s0 = read_xyz(f"{DEMO}/certified_s0.xyz")
    x_s4 = np.asarray(np.load(f"{RITS}/audit_rxn_ring6_elim_33_s4.npz",
                              allow_pickle=True)["x"], float).reshape(-1)

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    out = {}
    for tag, x in (("s0 (disputed)", x_s0), ("s4 (published champion)", x_s4)):
        pes = CachedDFTPES(tuple(syms), cfg, be, max_cache=4096)
        lam, V, Q = _projected_modes(np.asarray(pes.hessian(x)), x)
        v = Q @ V[:, 0]
        v /= np.linalg.norm(v)
        der = bond_derivatives(x, v)

        # How much of the mode's motion sits on the four reacting atoms vs everything else?
        disp = v.reshape(-1, 3)
        react_atoms = sorted({a for p in PAIRS for a in p})
        w = np.sum(disp ** 2, axis=1)
        frac = float(w[[a - 1 for a in react_atoms]].sum() / w.sum())

        print(f"\n=== {tag} ===  mode {lam[0]:+.5f} Ha/A^2 ({time.time()-t0:.0f}s)", flush=True)
        for lbl, dd in zip(LABEL, der):
            print(f"  d({lbl:18s})/ds = {dd:+.3f}", flush=True)
        print(f"  |d| on the four mapped bonds: {np.abs(der).sum():.3f} A per unit step", flush=True)
        print(f"  fraction of the mode's motion on the 4 reacting atoms: {frac:.1%} "
              f"(uniform would be {4/len(syms):.1%})", flush=True)
        out[tag] = dict(mode=float(lam[0]), derivatives=der.tolist(),
                        total=float(np.abs(der).sum()), reacting_fraction=frac)
        del pes

    a, b = out["s0 (disputed)"], out["s4 (published champion)"]
    print("\n================ READING ================", flush=True)
    print(f"  s0 moves the mapped bonds {a['total']:.3f} A/step, s4 moves them {b['total']:.3f}.",
          flush=True)
    if a["total"] > 0.5 * b["total"]:
        print("  s0's mode drives the SAME four-centre bond changes as the published champion's.\n"
              "  -> consistent with s0 being a conformer of the reaction TS, not a spectator saddle.",
              flush=True)
    else:
        print("  s0's mode barely touches the mapped bonds relative to s4's.\n"
              "  -> consistent with the 2026-07-28 verdict: a conformer-rearrangement saddle.",
              flush=True)
    json.dump(out, open(f"{OUT}/p12_rxn6_modes.json", "w"), indent=1)
    print(f"\nDONE {time.time()-t0:.0f}s", flush=True)
