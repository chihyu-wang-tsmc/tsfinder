"""Monomer conformer search: the one honest gap left in the separated-reactant reference.

`zero_close.py` certifies each monomer as a minimum. That is necessary and not sufficient: a
certified minimum is still only ONE minimum, and if a monomer has a lower-lying conformer then the
separated reference is too high by the difference -- which understates every barrier built on it,
the same direction of error as the uncertified complexes.

The reason this is worth doing rather than waving away is that it is the same objection that broke
the complex reference, so it must be answered rather than assumed small. The reason it is cheap is
that these are 11-18 atom molecules with no intermolecular degrees of freedom: RDKit can enumerate
their conformers exhaustively, and the DFT relaxations are minutes each, not the kilosecond slides
that the 33-atom complexes needed.

Method: ETKDG conformer ensemble per monomer -> MMFF prune -> DFT relax the distinct ones at
fmax_tol = 0.0015 -> Hessian on the winner. Report the spread. If the spread is below ~0.01 eV the
reference is conformer-insensitive and can be reported without the caveat; if it is not, the lowest
certified conformer becomes the reference and the caveat becomes a number.

Deliberately run AFTER zero_close.py rather than inside it: zero_close answers "is the stored monomer
a minimum", this answers "is it the right one", and conflating them would have made a slow script
slower without making either answer clearer.
"""
import numpy as np, time, os

EV = 27.2114
ROOT = "/home/mcc/tsml-tsmc/.scratch"
CK = f"{ROOT}/mono_conf.npz"
VENDOR_JSON = "/home/mcc/tsml-tsmc/data/vendor_reactions/vendor_reactions.json"
TIGHT, MAXIT, NCONF, RMS_PRUNE = 0.0015, 4000, 60, 0.25
MAXREL = 8   # DFT-relax at most this many per monomer, lowest MMFF first; the rest are logged

# Known blind spot, stated rather than left implicit: ETKDG prunes by heavy-atom RMS, so pure ROTOR
# states (the Si-O-H dihedral, methyl rotations) are never generated as distinct conformers -- the
# silanol returns 1 conformer at every threshold tried. Rotor barriers here are ~10 meV, and the same
# silanol enters all four reactions, so a rotor error shifts all four references identically and
# cancels out of every comparison between them. It does not cancel out of an absolute number.

# name -> (json reaction key, reactant fragment index)
MONOMERS = [("silanol", "rxn5_ring4_open_27", 0),
            ("ring4",   "rxn5_ring4_open_27", 1),
            ("ring6",   "rxn_ring6_elim_33",  1),
            ("acyclic", "rxn4_acyclic_26",    1)]


def ensemble(rxn_key, idx, seed=7):
    """(syms, [x0, ...]) -- map-number-ordered geometries, MMFF-pruned, ordered by MMFF energy."""
    import json
    from rdkit import Chem
    from rdkit.Chem import AllChem
    smi = json.load(open(VENDOR_JSON))["reactions"][rxn_key]["smiles"].split(">>")[0].split(".")[idx]
    m = Chem.MolFromSmiles(smi, sanitize=False)
    Chem.SanitizeMol(m)
    m = Chem.AddHs(m)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    ps.pruneRmsThresh = RMS_PRUNE
    ids = list(AllChem.EmbedMultipleConfs(m, numConfs=NCONF, params=ps))
    res = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=2000)
    order = sorted(range(len(ids)), key=lambda i: res[i][1])
    maps = sorted(a.GetAtomMapNum() for a in m.GetAtoms())
    sym = {a.GetAtomMapNum(): a.GetSymbol() for a in m.GetAtoms()}
    idx_of = {a.GetAtomMapNum(): a.GetIdx() for a in m.GetAtoms()}
    out = []
    for i in order:
        c = m.GetConformer(ids[i])
        out.append(np.array([[c.GetAtomPosition(idx_of[k]).x,
                              c.GetAtomPosition(idx_of[k]).y,
                              c.GetAtomPosition(idx_of[k]).z] for k in maps]).reshape(-1))
    return tuple(sym[k] for k in maps), out


if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.minimize import fire_minimize
    from atomistic_foundation.saddle.verify import classify_stationary_point
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}
    zc = dict(np.load(f"{ROOT}/zero_close.npz", allow_pickle=True)) if \
        os.path.exists(f"{ROOT}/zero_close.npz") else {}

    summary = {}
    for name, rkey, idx in MONOMERS:
        syms, xs_all = ensemble(rkey, idx)
        xs = xs_all[:MAXREL]
        if len(xs_all) > MAXREL:
            print(f"[{name}] CAP: {len(xs_all)} MMFF conformers generated, DFT-relaxing the "
                  f"{MAXREL} lowest; {len(xs_all) - MAXREL} not relaxed. Coverage is bounded here "
                  f"and the spread below is a lower bound on the true one.", flush=True)
        pes = CachedDFTPES(syms, cfg, be, max_cache=8192)
        incumbent = float(zc[f"e_mono_{name}"]) if f"e_mono_{name}" in zc else None
        print(f"\n=== {name}: {len(syms)} atoms, {len(xs)} distinct MMFF conformers "
              f"(incumbent E={incumbent if incumbent is None else f'{incumbent:.6f}'} Ha) ===",
              flush=True)
        best = (incumbent, None, "incumbent")
        for i, x0 in enumerate(xs):
            k = f"{name}_c{i}"
            if f"e_{k}" in st:
                e, x = float(st[f"e_{k}"]), st[f"x_{k}"]
                print(f"  [c{i}] CHECKPOINT E={e:.6f} Ha", flush=True)
            else:
                r = fire_minimize(pes, x0, fmax_tol=TIGHT, max_iter=MAXIT)
                x, e = r.x, float(pes.energy(r.x))
                st[f"e_{k}"], st[f"x_{k}"] = e, x
                np.savez(CK, **st)
                d = "" if incumbent is None else f" ({(e - incumbent) * EV:+.4f} eV vs incumbent)"
                print(f"  [c{i}] E={e:.6f} Ha{d} fmax={r.fmax:.5f} conv={r.converged} "
                      f"it={r.iterations}  ({time.time() - t0:.0f}s)", flush=True)
            if best[0] is None or e < best[0]:
                best = (e, x, f"c{i}")
        if best[1] is not None:
            c = classify_stationary_point(pes, best[1], fmax_tol=0.01)
            print(f"  [{name}] lowest is {best[2]} at {best[0]:.6f} Ha, n_negative={c.n_negative}, "
                  f"softest {np.round(np.asarray(c.vib_eigenvalues)[:4], 5)}", flush=True)
            st[f"x_best_{name}"], st[f"e_best_{name}"] = best[1], best[0]
            np.savez(CK, **st)
        spread = (max(float(st[f"e_{name}_c{i}"]) for i in range(len(xs)))
                  - min(float(st[f"e_{name}_c{i}"]) for i in range(len(xs)))) * EV
        gain = 0.0 if incumbent is None else (incumbent - best[0]) * EV
        summary[name] = (best[2], gain, spread, len(xs))
        print(f"  [{name}] conformer spread {spread:.4f} eV; "
              f"{'incumbent already lowest' if gain <= 0 else f'lower by {gain:.4f} eV'}", flush=True)
        del pes

    print("\n=== monomer conformer summary ===", flush=True)
    for name, (which, gain, spread, n) in summary.items():
        print(f"  {name:9} {n:2d} conformers, spread {spread:.4f} eV, "
              f"winner {which}, incumbent too high by {max(0.0, gain):.4f} eV", flush=True)
    print("\nEach reaction's separated reference drops by (silanol gain + partner gain), which RAISES\n"
          "its barrier by the same amount. Below ~0.01 eV the reference is conformer-insensitive.",
          flush=True)
    print(f"\nDONE {time.time() - t0:.0f}s", flush=True)
