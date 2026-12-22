"""Are reactions 5 and 7's pentacoordinate silicate intermediates actually minima?

Why this has to be asked
------------------------
The vendor report's headline finding is not a barrier, it is a mechanism: "none of these reactions
is the concerted four-centre metathesis the atom mappings suggest; both ring openings proceed
through a genuine pentacoordinate silicate." Everything downstream of that -- the process advice
that the lever is intermediate stability (Lewis bases, solvent, substituents) rather than a
concerted TS -- rests on those two species being real.

Neither has ever been Hessian-certified. The project rule that forbids a TS claim without n_neg = 1
applies just as much to a minimum claim without n_neg = 0, and reaction 6 has just shown what that
omission costs: its "pentacoordinate intermediate at +0.846 eV" came back n_neg = 1 (analytic
Hessian, two independent geometries), and a free relaxation at fmax_tol 0.0015 slid it 3.59 A
downhill, releasing 1.012 eV, breaking the O-Si contact 1.95 -> 3.37. It was a shoulder, not a
species, and the stepwise mechanism built on it was wrong.

The tempting objection -- "but rxn 5's landing CONVERGED, irc_rxn5.log says fmax->0.0082 (CONV)" --
is exactly the objection reaction 6 refuted. Its landing also converged (fmax 0.0057 against a
0.006 tolerance, 27 iterations, reproduced by two independent runs) and still slid 3.59 A. On a 27-
to 33-atom system with soft torsions, a force criterion at ~0.008 Ha/A is satisfied far above the
floor of a long shallow valley. Convergence at that tolerance is not evidence of a minimum.

Provenance of the two geometries differs, and that matters
----------------------------------------------------------
  rxn 5 (+1.065): saved as irc_rxn5.npz['x_forward']; `irc_check.py` did print fmax and converged.
                  Certify the stored geometry directly.
  rxn 7 (+0.948): NOT saved. `.scratch/rxn7v/finish.py:66` relaxes, prints only the energy and the
                  four distances, and discards `r`. It is a fifth script with the unreported-
                  convergence defect and the only one that also throws the geometry away. So the
                  landing has to be regenerated from the certified TS before it can be tested.

Two measurements per species, one spectral and one behavioural:
  1. analytic Hessian (M25, grid_response=True)  -> n_negative.  A minimum has 0.
  2. free relaxation at fmax_tol = 0.0015        -> where it actually goes.
A real species stays put under (2); a shoulder has room to run. Reaction 6 failed both, agreeing.

Everything checkpoints to penta_cert.npz: the tight relaxations run thousands of SCF solves and
must survive an interruption without repeating.
"""
import numpy as np, time, os

EV = 27.2114
ROOT = "/home/mcc/tsml-tsmc/.scratch"
CK = f"{ROOT}/penta_cert.npz"
TIGHT, LOOSE, MAXIT = 0.0015, 0.006, 4000

# 1-indexed, matching champions.py / finish.py: (b1, b2, f1, f2) = breaking x2, forming x2.
PAIRS = {"rxn5": [(9, 14), (1, 6), (9, 6), (1, 14)],
         "rxn7": [(13, 18), (1, 10), (13, 10), (1, 18)]}


def rep(x, pairs):
    p = np.asarray(x).reshape(-1, 3)
    return {f"{a}-{b}": round(float(np.linalg.norm(p[a - 1] - p[b - 1])), 3) for a, b in pairs}


def load():
    return dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}


def save(st):
    np.savez(CK, **st)


def certify(pes, tag, x, e_ref, pairs, t0, st):
    """Analytic Hessian + free relaxation at TIGHT. Returns (n_neg, e, e_relaxed)."""
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.verify import classify_stationary_point

    e = (float(pes.energy(x)) - e_ref) * EV
    if f"lam_{tag}" in st:
        lam = st[f"lam_{tag}"]
        n_neg = int(st[f"nneg_{tag}"])
        print(f"[{tag}] CHECKPOINT E={e:+.3f} eV  n_negative={n_neg}  softest {np.round(lam, 5)}",
              flush=True)
    else:
        # fmax_tol only labels `is_stationary`; the eigenvalue count is the question and is
        # reported either way.
        c = classify_stationary_point(pes, x, fmax_tol=0.01)
        lam = np.asarray(c.vib_eigenvalues)[:6]
        n_neg = int(c.n_negative)
        st[f"lam_{tag}"] = lam
        st[f"nneg_{tag}"] = n_neg
        save(st)
        print(f"[{tag}] E={e:+.3f} eV  {rep(x, pairs)}\n"
              f"    n_negative={n_neg}  fmax={c.fmax:.5f}  source={c.hessian_source}\n"
              f"    softest 6: {np.round(lam, 5)}  ({time.time() - t0:.0f}s)", flush=True)

    if f"x_tight_{tag}" in st:
        xt, et = st[f"x_tight_{tag}"], float(st[f"e_tight_{tag}"])
        print(f"[{tag}] CHECKPOINT tight E={et:+.3f}  {rep(xt, pairs)}", flush=True)
    else:
        r = fire_minimize(pes, x, fmax_tol=TIGHT, max_iter=MAXIT)
        xt = r.x
        et = (float(pes.energy(xt)) - e_ref) * EV
        st[f"x_tight_{tag}"] = xt
        st[f"e_tight_{tag}"] = et
        save(st)
        print(f"[{tag}] tight relaxation fmax_tol={TIGHT}: E={et:+.3f} eV  fmax={r.fmax:.5f} "
              f"conv={r.converged} it={r.iterations}  {rep(xt, pairs)}  ({time.time() - t0:.0f}s)",
              flush=True)

    moved = float(np.linalg.norm(xt - x))
    stayed = moved < 0.30 and abs(et - e) < 0.05
    print(f"[{tag}] VERDICT: n_negative={n_neg}; the tight relaxation moved {moved:.3f} A (norm) "
          f"and changed the energy by {et - e:+.3f} eV.\n"
          f"    -> {'a real minimum: certified species' if (n_neg == 0 and stayed) else
                    'NOT a certified intermediate' + (' (n_neg != 0)' if n_neg else '') +
                    ('' if stayed else ' (slid off)')}", flush=True)
    return n_neg, e, et


if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import _projected_modes

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    st = load()

    # ---------------- reaction 5: geometry in hand ----------------
    ep5 = np.load(f"{ROOT}/rxn5/endpoints.npz", allow_pickle=True)
    syms5 = tuple(ep5["syms"].tolist())
    e_r5 = float(ep5["e_react"])
    x_int5 = np.load(f"{ROOT}/irc_rxn5.npz", allow_pickle=True)["x_forward"]
    pes5 = CachedDFTPES(syms5, cfg, be, max_cache=16384)
    print(f"=== rxn 5 pentacoordinate intermediate (published +1.065 eV, {len(syms5)} atoms) ===",
          flush=True)
    certify(pes5, "rxn5", x_int5, e_r5, PAIRS["rxn5"], t0, st)
    del pes5

    # ---------------- reaction 7: geometry must be regenerated ----------------
    ep7 = np.load(f"{ROOT}/rxn7v/endpoints.npz", allow_pickle=True)
    syms7 = tuple(ep7["syms"].tolist())
    e_r7 = float(ep7["e_react"])
    x_ts7 = np.load(f"{ROOT}/rxn7v/ts_refined.npz", allow_pickle=True)["x"]
    pes7 = CachedDFTPES(syms7, cfg, be, max_cache=16384)
    print(f"\n=== rxn 7 pentacoordinate intermediate (published +0.948 eV, {len(syms7)} atoms) ===",
          flush=True)
    print(f"TS: E={(float(pes7.energy(x_ts7)) - e_r7) * EV:+.3f} eV  {rep(x_ts7, PAIRS['rxn7'])}",
          flush=True)

    if "x_land7" in st:
        x_land7 = st["x_land7"]
        print(f"[rxn7-regen] CHECKPOINT  {rep(x_land7, PAIRS['rxn7'])}", flush=True)
    else:
        H = pes7.hessian(x_ts7)
        lam, V, Q = _projected_modes(H, x_ts7)
        print(f"[rxn7-regen] analytic Hessian: lowest modes {np.round(lam[:4], 5)} "
              f"(finish.py's FD gave -0.193)  ({time.time() - t0:.0f}s)", flush=True)
        v = Q @ V[:, 0]
        v /= np.linalg.norm(v)
        step = 0.25 / float(np.max(np.linalg.norm(v.reshape(-1, 3), axis=1)))
        # The analytic mode's sign is arbitrary relative to finish.py's FD mode, so fix it by
        # geometry rather than by paying for two relaxations: the intermediate side SHORTENS C1-Si10
        # (TS -> 1.984) while the product side breaks it (-> 3.628).
        d = lambda x: float(np.linalg.norm(x.reshape(-1, 3)[0] - x.reshape(-1, 3)[9]))
        sign = +1.0 if d(x_ts7 + step * v) < d(x_ts7 - step * v) else -1.0
        print(f"[rxn7-regen] C1-Si10 at TS {d(x_ts7):.3f}; +v -> {d(x_ts7 + step * v):.3f}, "
              f"-v -> {d(x_ts7 - step * v):.3f}; intermediate side = {sign:+.0f}v", flush=True)
        r = fire_minimize(pes7, x_ts7 + sign * step * v, fmax_tol=LOOSE, max_iter=MAXIT)
        x_land7 = r.x
        st["x_land7"] = x_land7
        save(st)
        print(f"[rxn7-regen] E={(float(pes7.energy(x_land7)) - e_r7) * EV:+.3f} eV (finish.py "
              f"reported +0.948 at fmax_tol=0.01)  fmax={r.fmax:.5f} conv={r.converged} "
              f"it={r.iterations}  {rep(x_land7, PAIRS['rxn7'])}  ({time.time() - t0:.0f}s)",
              flush=True)

    certify(pes7, "rxn7", x_land7, e_r7, PAIRS["rxn7"], t0, st)
    print(f"\nDONE {time.time() - t0:.0f}s", flush=True)
