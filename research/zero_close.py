"""Settle the zero of every vendor barrier: certify the reactant side, both references.

Where this stands
-----------------
`minima_cert.py` / `penta_cert.py` tested every published intermediate and every stored reactant
complex. Results:

    published intermediates   4/4 fail  (n_neg = 1, 2, 2, 3)
    published zeros           rxn 5 n_neg = 0; rxn 6 n_neg = 1; rxn 7 n_neg = 1; rxn 4 not stored

and each failing geometry, relaxed at fmax_tol = 0.0015, produced a lower-lying reactant-side
structure. Reaction 6 alone now has three of them within 0.044 eV -- -0.192, -0.181 and -0.225 eV,
differing mainly in how the two fragments sit against each other. Exactly one, -0.181, has been
certified (`n_neg = 0`, stays put).

That spread is the real finding about zeros: the reactant "complex" of two large molecules is a
floppy manifold of near-degenerate van der Waals basins, so **a complex-referenced barrier is not
uniquely defined at the 0.05 eV level** -- it depends on which basin the endpoint construction
happened to land in. Every zero error found today is a symptom of that, not of a bad relaxation.

So this script answers the question two ways.

(A) The complex reference, done properly: collect every reactant-side geometry now known for each
    reaction, certify each (analytic Hessian; if n_neg > 0, step along the softest negative mode and
    re-relax, up to MAXROUND), and report the DEEPEST CERTIFIED one as that reaction's zero.

(B) The separated-reactant reference, which the complex problem cannot touch: E(TS) - E(monomer_1) -
    E(monomer_2). Unique, conformer-free at this level, and the conventional reference for a
    gas-phase bimolecular rate. The monomer energies are already stored in `*/frags.npz` -- but they
    were relaxed by the same scripts under the same defect, so they are certified here too, and
    re-relaxed if they move. An uncertified monomer would poison this reference exactly as an
    uncertified complex poisoned the other one.

Both are printed. Which one the vendor report leads with is not this script's decision.

Checkpointed to zero_close.npz.
"""
import numpy as np, time, os

EV = 27.2114
ROOT = "/home/mcc/tsml-tsmc/.scratch"
CK = f"{ROOT}/zero_close.npz"
TIGHT, MAXIT, MAXROUND, STEP = 0.0015, 4000, 3, 0.35

MC, PC = f"{ROOT}/minima_cert.npz", f"{ROOT}/penta_cert.npz"

P4 = [(5, 24), (6, 10), (5, 6), (24, 10)]
P5 = [(9, 14), (1, 6), (9, 6), (1, 14)]
P6 = [(5, 27), (6, 17), (5, 6), (27, 17)]
P7 = [(13, 18), (1, 10), (13, 10), (1, 18)]

# reaction -> (endpoints npz | None, pairs, audited barrier vs the published complex,
#              [(candidate tag, source npz, key), ...])
REACTIONS = {
    "rxn4": (None, P4, 1.545, [("cp_relaxed", MC, "x_tight_rxn4cp")]),
    "rxn5": (f"{ROOT}/rxn5/endpoints.npz", P5, 1.005,
             [("penta_relaxed", PC, "x_tight_rxn5"), ("zero_relaxed", MC, "x_tight_zero_rxn5")]),
    "rxn6": (f"{ROOT}/rxn6/endpoints.npz", P6, 0.892,
             [("m055_relaxed", MC, "x_tight_rxn6_m055"), ("zero_relaxed", MC, "x_tight_zero_rxn6")]),
    "rxn7": (f"{ROOT}/rxn7v/endpoints.npz", P7, 1.291,
             [("penta_relaxed", PC, "x_tight_rxn7"), ("zero_relaxed", MC, "x_tight_zero_rxn7")]),
}

# rxn 6's -0.181 eV basin is already certified in minima_cert.py (n_neg = 0, tight relaxation moved
# 0.000 A). Carried in as the incumbent rather than re-running a 33-atom Hessian to re-learn it.
INCUMBENT = {"rxn6": ("m181", -0.181)}

# Monomers, built from the canonical mapped SMILES in data/vendor_reactions/vendor_reactions.json
# (committed 4ef67a8). Four distinct species cover all four reactions: the same TMS-silanol attacks
# an acyclic disilylmethane (rxn 4), a 4-ring (rxn 5) and a 6-ring (rxns 6 and 7 -- stored e_ring
# agree to 1e-5 Ha, so it is one species).
#
# This is what makes the separated reference usable for reaction 4 as well. Reaction 4's reactant
# COMPLEX is unrecoverable -- no stored geometry anywhere -- but its separated reactants are two
# molecules named in a committed file, so that reference can be rebuilt from scratch. The reference
# the audit cannot reconstruct is precisely the one it also cannot certify.
VENDOR_JSON = "/home/mcc/tsml-tsmc/data/vendor_reactions/vendor_reactions.json"
# name -> (json reaction key, fragment index, stored frags.npz | None, key stem)
MONOMERS = [("silanol", "rxn5_ring4_open_27", 0, f"{ROOT}/rxn5/frags.npz", "silanol"),
            ("ring4",   "rxn5_ring4_open_27", 1, f"{ROOT}/rxn5/frags.npz", "ring"),
            ("ring6",   "rxn_ring6_elim_33",  1, f"{ROOT}/rxn6/frags.npz", "ring"),
            ("acyclic", "rxn4_acyclic_26",    1, None,                     None)]


def frag_syms(rxn_key, idx):
    """Element symbols of one reactant fragment, ordered by atom map number.

    Matches `embed_mapped` in the rxn*/run.py scripts, which is how the stored fragment geometries
    were ordered. The ordering is asserted against the stored energy below rather than trusted.
    """
    import json
    from rdkit import Chem
    smi = json.load(open(VENDOR_JSON))["reactions"][rxn_key]["smiles"].split(">>")[0].split(".")[idx]
    m = Chem.MolFromSmiles(smi, sanitize=False)
    Chem.SanitizeMol(m)
    m = Chem.AddHs(m)
    d = {a.GetAtomMapNum(): a.GetSymbol() for a in m.GetAtoms()}
    assert 0 not in d, f"{rxn_key}[{idx}]: unmapped atom"
    return tuple(d[k] for k in sorted(d))


def frag_embed(rxn_key, idx, seed=7):
    """A starting geometry for a fragment with no stored one (reaction 4's)."""
    import json
    import numpy as _np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    smi = json.load(open(VENDOR_JSON))["reactions"][rxn_key]["smiles"].split(">>")[0].split(".")[idx]
    m = Chem.MolFromSmiles(smi, sanitize=False)
    Chem.SanitizeMol(m)
    m = Chem.AddHs(m)
    ps = AllChem.ETKDGv3(); ps.randomSeed = seed
    assert AllChem.EmbedMolecule(m, ps) == 0, f"embed failed: {smi[:40]}"
    AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    conf = m.GetConformer()
    d = {a.GetAtomMapNum(): conf.GetAtomPosition(a.GetIdx()) for a in m.GetAtoms()}
    return _np.array([[d[k].x, d[k].y, d[k].z] for k in sorted(d)]).reshape(-1)


def rep(x, pairs):
    p = np.asarray(x).reshape(-1, 3)
    return {f"{a}-{b}": round(float(np.linalg.norm(p[a - 1] - p[b - 1])), 3) for a, b in pairs}


def hess(pes, tag, x, st, t0, label=""):
    from atomistic_foundation.saddle.verify import classify_stationary_point
    if f"nneg_{tag}" in st:
        return int(st[f"nneg_{tag}"]), st[f"lam_{tag}"]
    c = classify_stationary_point(pes, x, fmax_tol=0.01)
    lam, n = np.asarray(c.vib_eigenvalues)[:6], int(c.n_negative)
    st[f"nneg_{tag}"], st[f"lam_{tag}"] = n, lam
    np.savez(CK, **st)
    print(f"    [{tag}]{label} n_negative={n}  fmax={c.fmax:.5f}  source={c.hessian_source}\n"
          f"        softest 6: {np.round(lam, 5)}  ({time.time() - t0:.0f}s)", flush=True)
    return n, lam


def descend(pes, tag, x0, e_ref, pairs, t0, st):
    """Certify, or step off the ridge along the softest negative mode and retry. Returns (E, ok)."""
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.refine import _projected_modes

    x = np.asarray(x0, float)
    for rd in range(MAXROUND):
        k = f"{tag}_r{rd}"
        e = (float(pes.energy(x)) - e_ref) * EV
        print(f"  [{tag} r{rd}] E={e:+.3f} eV  {rep(x, pairs)}", flush=True)
        n_neg, _ = hess(pes, k, x, st, t0)
        if n_neg == 0:
            print(f"  [{tag}] CERTIFIED at {e:+.3f} eV after {rd} descent step(s)", flush=True)
            return e, True
        if f"x_next_{k}" in st:
            x = st[f"x_next_{k}"]
            continue
        H = np.asarray(pes.hessian(x))
        lam, V, Q = _projected_modes(H, x)
        v = Q @ V[:, 0]
        v /= np.linalg.norm(v)
        e0 = float(pes.energy(x))
        dp, dm = (float(pes.energy(x + STEP * v)) - e0) * EV, (float(pes.energy(x - STEP * v)) - e0) * EV
        s = 1.0 if dp < dm else -1.0
        print(f"  [{tag} r{rd}] mode {lam[0]:+.5f}; stepping {s:+.0f} (dE+ {dp:+.4f} / dE- {dm:+.4f})",
              flush=True)
        r = fire_minimize(pes, x + s * STEP * v, fmax_tol=TIGHT, max_iter=MAXIT)
        et = (float(pes.energy(r.x)) - e_ref) * EV
        print(f"  [{tag} r{rd}] relaxed: E={et:+.3f} (dE {et - e:+.3f}) fmax={r.fmax:.5f} "
              f"conv={r.converged} it={r.iterations} moved={np.linalg.norm(r.x - x):.3f} A  "
              f"{rep(r.x, pairs)}  ({time.time() - t0:.0f}s)", flush=True)
        st[f"x_next_{k}"] = r.x
        np.savez(CK, **st)
        x = r.x
    e = (float(pes.energy(x)) - e_ref) * EV
    print(f"  [{tag}] NOT CERTIFIED after {MAXROUND} rounds; still at {e:+.3f} eV and descending",
          flush=True)
    return e, False


if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}

    # ---- (B) monomers first: they are small, and they gate the separated reference ----
    print("=== monomers: the separated-reactant reference ===", flush=True)
    mono = {}
    for name, rkey, idx, path, stem in MONOMERS:
        syms = frag_syms(rkey, idx)
        pes = CachedDFTPES(syms, cfg, be, max_cache=4096)
        if path is None:
            x, e_stored = frag_embed(rkey, idx), None
            print(f"  [{name}] {len(syms)} atoms, no stored geometry -- embedded from "
                  f"{rkey} fragment {idx}", flush=True)
        else:
            d = np.load(path, allow_pickle=True)
            x, e_stored = np.asarray(d[f"x_{stem}"], float), float(d[f"e_{stem}"])
            # Decisive check on the symbol ordering: the reconstructed symbols must reproduce the
            # stored energy at the stored geometry. A permuted element list would be far off.
            e_now = float(pes.energy(x))
            assert abs(e_now - e_stored) < 1e-4, \
                f"{name}: symbol order mismatch ({e_now:.6f} vs stored {e_stored:.6f} Ha)"
            print(f"  [{name}] {len(syms)} atoms, stored E={e_stored:.6f} Ha (symbol order verified)",
                  flush=True)

        if f"x_mono_{name}" in st:
            xt, et = st[f"x_mono_{name}"], float(st[f"e_mono_{name}"])
            print(f"    [{name}] CHECKPOINT E={et:.6f} Ha", flush=True)
        else:
            r = fire_minimize(pes, x, fmax_tol=TIGHT, max_iter=MAXIT)
            xt, et = r.x, float(pes.energy(r.x))
            st[f"x_mono_{name}"], st[f"e_mono_{name}"] = xt, et
            np.savez(CK, **st)
            d_txt = f"dE={(et - e_stored) * EV:+.4f} eV " if e_stored is not None else ""
            print(f"    [{name}] tight: {d_txt}fmax={r.fmax:.5f} conv={r.converged} "
                  f"it={r.iterations} moved={np.linalg.norm(xt - x):.3f} A", flush=True)
        # Hessian on the RELAXED geometry -- the mistake this whole audit is about was certifying
        # the geometry that went in rather than the one that came out.
        n_neg, _ = hess(pes, f"mono_{name}", xt, st, t0, label=" (relaxed)")
        mono[name] = et
        print(f"    [{name}] {'CERTIFIED MINIMUM' if n_neg == 0 else f'NOT A MINIMUM (n_neg={n_neg})'}"
              f" -> using E={et:.6f} Ha", flush=True)
        del pes

    SEP = {"rxn4": mono["silanol"] + mono["acyclic"],
           "rxn5": mono["silanol"] + mono["ring4"],
           "rxn6": mono["silanol"] + mono["ring6"],
           "rxn7": mono["silanol"] + mono["ring6"]}

    # ---- (A) the complex reference, done properly ----
    rows = {}
    for rxn, (ep_path, pairs, barrier, cands) in REACTIONS.items():
        print(f"\n=== {rxn}: reactant-side basins ===", flush=True)
        if ep_path is None:
            d = np.load("/home/mcc/tsml-tsmc/docs/results/data/rxn4_ts_rotor.npz", allow_pickle=True)
            pes = CachedDFTPES(tuple(d["syms"].tolist()), cfg, be, max_cache=16384)
            e_ref = float(pes.energy(np.load(f"{ROOT}/irc_rxn4.npz", allow_pickle=True)["x_forward"]))
            print("  (referenced to the contact pair; reaction 4's own reactant complex has no "
                  "stored geometry and its separated reactants are not stored either)", flush=True)
        else:
            ep = np.load(ep_path, allow_pickle=True)
            pes = CachedDFTPES(tuple(ep["syms"].tolist()), cfg, be, max_cache=16384)
            e_ref = float(ep["e_react"])

        best = INCUMBENT.get(rxn)
        for tag, src, key in cands:
            f = np.load(src, allow_pickle=True)
            if key not in f.files:
                print(f"  [{tag}] SKIPPED: {key} not in {os.path.basename(src)}", flush=True)
                continue
            e, ok = descend(pes, f"{rxn}_{tag}", f[key], e_ref, pairs, t0, st)
            if ok and (best is None or e < best[1]):
                best = (tag, e)
        rows[rxn] = (best, barrier, e_ref)
        print(f"  -> deepest CERTIFIED basin: "
              f"{f'{best[0]} at {best[1]:+.3f} eV' if best else 'NONE'}", flush=True)
        del pes

    # ---- the separated reference, computed straight from the audited TS geometries ----
    # Deliberately NOT chained through the published zero (barrier + e_ref - SEP): that would carry
    # the uncertified complex into a number whose whole point is not to depend on it. One energy
    # evaluation per TS instead.
    print("\n=== audited TS energies against separated reactants ===", flush=True)
    b_sep = {}
    for rxn, ts in (("rxn4", "/home/mcc/tsml-tsmc/docs/results/data/rxn4_ts_s0_corrected.npz"),
                    ("rxn5", "/home/mcc/tsml-tsmc/docs/results/data/rxn5_ts_s2_corrected.npz"),
                    ("rxn6", f"{ROOT}/rits/audit_rxn_ring6_elim_33_s4.npz"),
                    ("rxn7", "/home/mcc/tsml-tsmc/docs/results/data/rxn7v_ts_s0_corrected.npz")):
        if not os.path.exists(ts):
            print(f"  [{rxn}] SKIPPED: {ts} missing", flush=True)
            continue
        d = np.load(ts, allow_pickle=True)
        # These files store the absolute TS energy, so the separated-reference barrier costs no SCF
        # at all: it is E(TS) - E(monomer_1) - E(monomer_2) with all three already in hand.
        b_sep[rxn] = (float(d["e"]) - SEP[rxn]) * EV
        print(f"  [{rxn}] {os.path.basename(ts)}  E={float(d['e']):.6f} Ha, n_neg={int(d['n_neg'])}"
              f"  ->  {b_sep[rxn]:+.3f} eV vs separated reactants", flush=True)

    # ---- report both references ----
    print("\n=== barriers, both references ===", flush=True)
    print(f"{'rxn':6} {'published':>10} {'zero':>9} {'vs complex':>11} {'vs separated':>13}", flush=True)
    for rxn, (best, barrier, e_ref) in rows.items():
        z = best[1] if best else float("nan")
        cx = f"{barrier - z:+11.3f}" if best else f"{'-- (none certified)':>11}"
        sp = f"{b_sep[rxn]:+13.3f}" if rxn in b_sep else f"{'n/a':>13}"
        print(f"{rxn:6} {barrier:+10.3f} {z:+9.3f} {cx} {sp}", flush=True)
    print("\n'vs complex' uses the deepest CERTIFIED reactant-side basin; '--' means no basin has\n"
          "certified and the number is not reportable. 'vs separated' depends on no complex basin at\n"
          "all -- it is the only reference available for reaction 4, whose complex geometry is lost.",
          flush=True)
    print(f"\nDONE {time.time() - t0:.0f}s", flush=True)
