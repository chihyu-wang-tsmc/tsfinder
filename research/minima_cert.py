"""Certify every remaining uncertified minimum in the vendor set: n_neg = 0, or it is not a species.

Scope, and why it is this wide
------------------------------
Four vendor reactions, four published intermediates, and until 2026-07-31 not one of them had a
Hessian. All four were accepted because `fire_minimize` reported `converged` at `fmax_tol = 0.01`.
Two have now been tested and both failed:
  rxn 6's O-Si adduct (+0.846)          -> n_negative = 1, slid 3.591 A / -1.012 eV
  rxn 5's pentacoordinate Si (+1.065)   -> n_negative = 2
(rxn 7's is in `penta_cert.py`.) That is 2 for 2 against, so the prior on the remaining ones is bad
and guessing is not appropriate.

This script closes the rest:

  rxn 4's contact pair (+0.405). Same provenance -- `.scratch/irc_rxn4.log` reads
      `forward: fmax->0.0083 (CONV) it=44`, the identical tolerance regime. It carries reaction 4's
      "stepwise" mechanism claim.

  rxn 6's two deeper reactant-side complexes (-0.055 and -0.181 eV). These are the opposite kind of
      risk: not a claim to be knocked down but a correction waiting to be allowed in. Both sit BELOW
      the published zero, so if either is real the reference for every rxn 6 barrier moves and the
      absolute number changes by up to 0.18 eV. They must not move it until certified -- which is
      why rxn 6's revised barrier currently ships with that uncertainty attached rather than with a
      lower zero silently applied.

Two tests each, spectral and behavioural, as for the others: analytic Hessian (M25) for n_negative,
then a free relaxation at fmax_tol = 0.0015 to see whether it stays. A real minimum does both.

Checkpointed to minima_cert.npz; the tight relaxations are the expensive half and must survive an
interruption.
"""
import numpy as np, time, os

EV = 27.2114
ROOT = "/home/mcc/tsml-tsmc/.scratch"
CK = f"{ROOT}/minima_cert.npz"
TIGHT, MAXIT = 0.0015, 4000

RXN4_PAIRS = [(5, 24), (6, 10), (5, 6), (24, 10)]     # O5-H24, Si6-C10, O5-Si6, H24-C10
RXN6_PAIRS = [(5, 27), (6, 17), (5, 6), (27, 17)]     # O5-H27, Si6-Cl17, O5-Si6, H27-Cl17


def rep(x, pairs):
    p = np.asarray(x).reshape(-1, 3)
    return {f"{a}-{b}": round(float(np.linalg.norm(p[a - 1] - p[b - 1])), 3) for a, b in pairs}


def certify(pes, tag, x, e_ref, pairs, t0, st):
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.verify import classify_stationary_point

    e = (float(pes.energy(x)) - e_ref) * EV
    if f"nneg_{tag}" in st:
        lam, n_neg = st[f"lam_{tag}"], int(st[f"nneg_{tag}"])
        print(f"[{tag}] CHECKPOINT E={e:+.3f} n_negative={n_neg} softest {np.round(lam, 5)}",
              flush=True)
    else:
        c = classify_stationary_point(pes, x, fmax_tol=0.01)
        lam = np.asarray(c.vib_eigenvalues)[:6]
        n_neg = int(c.n_negative)
        st[f"lam_{tag}"] = lam
        st[f"nneg_{tag}"] = n_neg
        np.savez(CK, **st)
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
        np.savez(CK, **st)
        print(f"[{tag}] tight fmax_tol={TIGHT}: E={et:+.3f} eV fmax={r.fmax:.5f} conv={r.converged} "
              f"it={r.iterations}  {rep(xt, pairs)}  ({time.time() - t0:.0f}s)", flush=True)

    moved = float(np.linalg.norm(xt - x))
    stayed = moved < 0.30 and abs(et - e) < 0.05
    ok = n_neg == 0 and stayed
    print(f"[{tag}] VERDICT: n_negative={n_neg}; tight relaxation moved {moved:.3f} A and changed "
          f"the energy by {et - e:+.3f} eV -> "
          f"{'CERTIFIED MINIMUM' if ok else 'NOT a certified minimum'}", flush=True)
    return n_neg, e, et


if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}

    # ---- rxn 4 contact pair (+0.405): does reaction 4's stepwise claim have a species under it? ----
    d4 = np.load("/home/mcc/tsml-tsmc/docs/results/data/rxn4_ts_rotor.npz", allow_pickle=True)
    syms4 = tuple(d4["syms"].tolist())
    x_cp4 = np.load(f"{ROOT}/irc_rxn4.npz", allow_pickle=True)["x_forward"]
    pes4 = CachedDFTPES(syms4, cfg, be, max_cache=16384)
    # No reactant-complex energy is stored for rxn 4 here; report against the contact pair itself, so
    # the question asked is only "does it stay?" -- which is the question that matters.
    print(f"=== rxn 4 contact pair (published +0.405 eV, {len(syms4)} atoms) ===", flush=True)
    certify(pes4, "rxn4cp", x_cp4, float(pes4.energy(x_cp4)), RXN4_PAIRS, t0, st)
    del pes4

    # ---- rxn 6's two deeper reactant-side complexes: may lower the zero, if they are real ----
    ep6 = np.load(f"{ROOT}/rxn6/endpoints.npz", allow_pickle=True)
    syms6 = tuple(ep6["syms"].tolist())
    e_r6 = float(ep6["e_react"])
    pes6 = CachedDFTPES(syms6, cfg, be, max_cache=16384)
    print(f"\n=== rxn 6 deeper reactant-side complexes (zero is currently 0.000 by definition) ===",
          flush=True)
    for tag, path, key in (("rxn6_m055", f"{ROOT}/rxn6_inward.npz", "x_free"),
                           ("rxn6_m181", f"{ROOT}/rxn6_adduct_cert.npz", "x_tight")):
        certify(pes6, tag, np.load(path, allow_pickle=True)[key], e_r6, RXN6_PAIRS, t0, st)
    del pes6

    # ---- the zeros themselves: no reactant complex has ever been certified either ----
    # Every barrier in the vendor report is E(TS) - E(reactant complex), and the second term is a
    # geometry relaxed to fmax_tol = 0.005 with no Hessian -- neither the endpoint-construction
    # document nor any of the three endpoint scripts calls `classify_stationary_point`. The error
    # here runs the OPPOSITE way from the intermediates: if a zero is too high, its barrier is
    # UNDERstated, so it does not cancel against anything. Deeper structures have already turned up
    # beneath two of them (rxn 6 by 0.181 eV, rxn 5 by 0.079 eV) as a by-product of other work.
    print(f"\n=== reactant complexes: the zero of every published barrier ===", flush=True)
    for tag, ep_path, pairs in (("zero_rxn5", f"{ROOT}/rxn5/endpoints.npz", [(9, 14), (1, 6), (9, 6), (1, 14)]),
                                ("zero_rxn6", f"{ROOT}/rxn6/endpoints.npz", RXN6_PAIRS),
                                ("zero_rxn7", f"{ROOT}/rxn7v/endpoints.npz", [(13, 18), (1, 10), (13, 10), (1, 18)])):
        ep = np.load(ep_path, allow_pickle=True)
        pes = CachedDFTPES(tuple(ep["syms"].tolist()), cfg, be, max_cache=16384)
        certify(pes, tag, ep["x_react"], float(ep["e_react"]), pairs, t0, st)
        del pes
    # rxn 4 has no endpoints.npz under .scratch; its zero still needs locating before it can be
    # certified. Recorded rather than skipped silently.
    print("[zero_rxn4] NOT RUN: reaction 4's reactant-complex geometry is not stored under "
          ".scratch/*/endpoints.npz and must be located first.", flush=True)

    print(f"\nDONE {time.time() - t0:.0f}s", flush=True)
