"""P7a: rebuild rxn 4's endpoints from the mapped SMILES — no IRC/TS-derived geometry anywhere.

Two reasons (pre-registered in the LOO amendment): (1) the only stored rxn 4 reactant-side
geometries descend from the TS via IRC, which would leak basin information into a leave-one-out
search; (2) rxn 4's published zero was never saved — this rebuild finally gives the reaction a
reproducible endpoint record, closing the audit's oldest gap.

Protocol verbatim from the production endpoint construction (rxn6/run.py): per-fragment ETKDG embed
from the mapped SMILES -> DFT relax (fmax 0.005) -> rigid-body placement at vdW contact with the
reacting pairs facing (reactant: O5->Si6, H24->C10; product: O5->H24, Si6->C10 reverse-facing) ->
free DFT relax of the complex (fmax 0.005) -> acceptance: binding in (-0.6, +0.05) eV.
Checkpointed. cupy process; measured to coexist with the running torch fold-training (Default
compute mode, no MPS).
"""
import os, sys, json, time
import numpy as np

REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
CK = f"{OUT}/rxn4_endpoints_rebuilt.npz"
EV = 27.2114
VDW = {"H": 1.10, "C": 1.70, "O": 1.52, "Si": 2.10, "Cl": 1.75}

if __name__ == "__main__":
    t0 = time.time()
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.minimize import fire_minimize, _fmax

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    s = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}

    smi = json.load(open(f"{REPO}/data/vendor_reactions/vendor_reactions.json"))["reactions"][
        "rxn4_acyclic_26"]["smiles"]
    react_smis = smi.split(">>")[0].split(".")
    prod_smis = smi.split(">>")[1].split(".")
    print(f"rxn4: {len(react_smis)} reactant / {len(prod_smis)} product fragments", flush=True)

    def embed_mapped(s_, seed=7):
        m = Chem.MolFromSmiles(s_, sanitize=False)
        Chem.SanitizeMol(m)
        m = Chem.AddHs(m)
        ps = AllChem.ETKDGv3(); ps.randomSeed = seed
        assert AllChem.EmbedMolecule(m, ps) == 0
        AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
        conf = m.GetConformer()
        d = {}
        for a in m.GetAtoms():
            assert a.GetAtomMapNum() > 0
            p = conf.GetAtomPosition(a.GetIdx())
            d[a.GetAtomMapNum()] = (a.GetSymbol(), np.array([p.x, p.y, p.z]))
        maps = sorted(d)
        return maps, tuple(d[k][0] for k in maps), np.array([d[k][1] for k in maps])

    def relax(name, s_):
        maps, syms, x0 = embed_mapped(s_)
        if f"fx_{name}" in s:
            x, e = np.asarray(s[f"fx_{name}"]).reshape(-1, 3), float(s[f"fe_{name}"])
            print(f"{name}: checkpoint E={e:.6f}", flush=True)
        else:
            pes = CachedDFTPES(syms, cfg, be, max_cache=2048)
            r = fire_minimize(pes, x0.reshape(-1), fmax_tol=0.005, max_iter=400)
            x, e = r.x.reshape(-1, 3), r.energy
            s[f"fx_{name}"], s[f"fe_{name}"] = r.x, e
            np.savez(CK, **s)
            print(f"{name}: {len(maps)} atoms fmax->{r.fmax:.4f} ({'CONV' if r.converged else 'NOT'}) "
                  f"it={r.iterations} E={e:.6f} ({time.time()-t0:.0f}s)", flush=True)
        return dict(maps=maps, syms=syms, energy=e, pos={k: x[i] for i, k in enumerate(maps)})

    silR = relax("silanolR", react_smis[0])
    subR = relax("substrateR", react_smis[1])
    sxP = relax("siloxaneP", prod_smis[0])
    mcP = relax("methylchlorosilaneP", prod_smis[1])

    def place(fa, fb, contacts, d0=3.60, n_start=64, seed=11):
        posA = np.array([fa["pos"][k] for k in fa["maps"]])
        posB0 = np.array([fb["pos"][k] for k in fb["maps"]]); posB0 = posB0 - posB0.mean(axis=0)
        iA = [fa["maps"].index(a) for a, _ in contacts]
        iB = [fb["maps"].index(b) for _, b in contacts]
        rmin = 0.85 * (np.array([VDW[s_] for s_ in fa["syms"]])[:, None]
                       + np.array([VDW[s_] for s_ in fb["syms"]])[None, :])
        ctr = posA[iA].mean(axis=0)
        v = ctr - posA.mean(axis=0); nrm = np.linalg.norm(v)
        aim = ctr + 3.0 * (v / nrm if nrm > 1e-8 else np.array([0., 0., 1.]))
        rng = np.random.default_rng(seed)

        def unpack(p):
            return posB0 @ Rotation.from_rotvec(p[3:]).as_matrix().T + p[:3]

        def obj(p):
            pB = unpack(p)
            d = np.linalg.norm(posA[:, None, :] - pB[None, :, :], axis=-1)
            e = 10.0 * np.sum((d[iA, iB] - d0) ** 2)
            viol = np.maximum(0.0, rmin - d); viol[iA, iB] = 0.0
            return e + 5.0 * np.sum(viol ** 2)

        best = None
        for _ in range(n_start):
            p0 = np.concatenate([aim + rng.normal(0, 0.8, 3), rng.normal(0, 2.0, 3)])
            r = minimize(obj, p0, method="L-BFGS-B")
            pB = unpack(r.x)
            d = np.linalg.norm(posA[:, None, :] - pB[None, :, :], axis=-1)
            dc = d[iA, iB].copy(); dm = d.copy(); dm[iA, iB] = np.inf
            score = (r.fun, -float(dm.min()))
            if best is None or score < best[0]:
                best = (score, pB, float(dm.min()), dc)
        return best[1], best[2], best[3]

    JOBS = {"react": (silR, subR, [(5, 6), (24, 10)]),
            "prod": (sxP, mcP, [(5, 24), (6, 10)])}
    for name, (fa, fb, contacts) in JOBS.items():
        if f"x_{name}" in s:
            print(f"{name}: checkpoint", flush=True)
            continue
        posB, gap, dc = place(fa, fb, contacts)
        lbl = " ".join(f"{a}-{b}={v:.2f}" for (a, b), v in zip(contacts, dc))
        print(f"\n{name}: placed, gap {gap:.2f} A, contacts {lbl}", flush=True)
        allpos = dict(fa["pos"]); allpos.update({k: posB[i] for i, k in enumerate(fb["maps"])})
        maps = sorted(allpos)
        assert maps == list(range(1, 27)), f"map coverage broken: {maps}"
        sym_of = dict(zip(fa["maps"], fa["syms"])) | dict(zip(fb["maps"], fb["syms"]))
        syms = tuple(sym_of[k] for k in maps)
        x0 = np.array([allpos[k] for k in maps]).reshape(-1)
        pes = CachedDFTPES(syms, cfg, be, max_cache=4096)
        f0 = _fmax(-pes.gradient(x0))
        r = fire_minimize(pes, x0, fmax_tol=0.005, max_iter=300)
        e_sep = fa["energy"] + fb["energy"]
        bind = (r.energy - e_sep) * EV
        print(f"{name}: fmax {f0:.3f}->{r.fmax:.4f} ({'CONV' if r.converged else 'NOT'}) "
              f"it={r.iterations}  BINDING = {bind:+.3f} eV "
              f"({'OK' if -0.6 < bind < 0.05 else 'OUT OF RANGE'}) ({time.time()-t0:.0f}s)", flush=True)
        s[f"x_{name}"], s[f"e_{name}"], s[f"esep_{name}"] = r.x, r.energy, e_sep
        s["syms"] = np.array(syms)
        np.savez(CK, **s)

    br = (float(s["e_react"]) - float(s["esep_react"])) * EV
    bp = (float(s["e_prod"]) - float(s["esep_prod"])) * EV
    print(f"\nrxn4 endpoints REBUILT: binding react {br:+.3f} / prod {bp:+.3f} eV | "
          f"rxn(complex) {(float(s['e_prod'])-float(s['e_react']))*EV:+.2f} eV", flush=True)
    print(f"DONE {time.time()-t0:.0f}s", flush=True)
