"""Vendor reaction 7 (the 4th mapped reaction, 33 atoms): (CH3)3Si-OH + 6-ring (SiCl2-CH2)3 ->
ring-opened siloxane adduct. Ring-opening mechanism, same class as reaction 5 but on the larger
(unstrained) 6-ring: O13-H18 + C1-Si10 break, O13-Si10 + C1-H18 form.
Topology: bimolecular -> UNIMOLECULAR (reactant complex assembled; product one molecule).

Every earned rule applied:
 - fragments AND complexes to fmax 0.005
 - placement pins ONLY the primary attack contact O13->Si10 (rxn-6 lesson: O13-H18 are bonded,
   pinning both forming contacts over-constrains and strains the complex)
 - binding acceptance (-0.6, +0.05) eV, hard gate
 - product: single relaxed molecule, connectivity gate (ring OPEN: C1-Si10 > 2.5; O13-Si10 < 2.0;
   C1-H18 < 1.3)
 - drive the two FORMING bonds only (both require the silanol to engage; ring breaks in response)
 - free diagnostic at the top: all four mapped bonds intermediate
Prediction, stated before energies: the 6-ring is nearly unstrained (vs the 4-ring's ~1.2 eV
strain), so the barrier should sit ABOVE reaction 5's +1.208 eV — closer to the acyclic reaction
4's +2.0 eV — and the reaction energy should be markedly less exothermic than rxn 5's -2.54 eV.
"""
import os
import time
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from rdkit import Chem
from rdkit.Chem import AllChem
from ts_finder.method.config import MethodConfig
from ts_finder.method.backends import get_backend
from atomistic_foundation.saddle.dft_pes import CachedDFTPES
from atomistic_foundation.saddle.minimize import fire_minimize, _fmax

if __name__ == "__main__":
    SCR = "/home/mcc/tsml-tsmc/.scratch/rxn7v"
    os.makedirs(SCR, exist_ok=True)
    EV = 27.2114
    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    t0 = time.time()
    VDW = {"H": 1.10, "C": 1.70, "O": 1.52, "Si": 2.10, "Cl": 1.75}

    SILANOL = "[O:13]([Si:14]([C:15]([H:19])([H:20])[H:21])([C:16]([H:22])([H:23])[H:24])[C:17]([H:25])([H:26])[H:27])[H:18]"
    RING = "[C:1]1([H:28])([H:29])[Si:2]([Cl:3])([Cl:4])[C:5]([H:30])([H:31])[Si:6]([Cl:7])([Cl:8])[C:9]([H:32])([H:33])[Si:10]1([Cl:11])[Cl:12]"
    PRODUCT = "[C:1]([Si:2]([Cl:3])([Cl:4])[C:5]([Si:6]([Cl:7])([Cl:8])[C:9]([Si:10]([Cl:11])([Cl:12])[O:13][Si:14]([C:15]([H:19])([H:20])[H:21])([C:16]([H:22])([H:23])[H:24])[C:17]([H:25])([H:26])[H:27])([H:32])[H:33])([H:30])[H:31])([H:18])([H:28])[H:29]"

    def embed_mapped(smi, seed=7):
        m = Chem.MolFromSmiles(smi, sanitize=False)
        Chem.SanitizeMol(m)
        m = Chem.AddHs(m)
        ps = AllChem.ETKDGv3(); ps.randomSeed = seed
        assert AllChem.EmbedMolecule(m, ps) == 0, f"embed failed: {smi[:40]}"
        AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
        conf = m.GetConformer()
        d = {}
        for a in m.GetAtoms():
            assert a.GetAtomMapNum() > 0
            p = conf.GetAtomPosition(a.GetIdx())
            d[a.GetAtomMapNum()] = (a.GetSymbol(), np.array([p.x, p.y, p.z]))
        maps = sorted(d)
        return maps, tuple(d[k][0] for k in maps), np.array([d[k][1] for k in maps])

    CKF = f"{SCR}/frags.npz"
    _saved = dict(np.load(CKF, allow_pickle=True)) if os.path.exists(CKF) else {}

    def relax(name, smi):
        maps, syms, x0 = embed_mapped(smi)
        if f"x_{name}" in _saved:
            x, e = _saved[f"x_{name}"].reshape(-1, 3), float(_saved[f"e_{name}"])
            print(f"{name}: {len(maps)} atoms E={e:.6f} (checkpoint)", flush=True)
        else:
            pes = CachedDFTPES(syms, cfg, be, max_cache=2048)
            r = fire_minimize(pes, x0.reshape(-1), fmax_tol=0.005, max_iter=400)
            x, e = r.x.reshape(-1, 3), r.energy
            _saved[f"x_{name}"] = r.x
            _saved[f"e_{name}"] = e
            np.savez(CKF, **_saved)
            print(f"{name}: {len(maps)} atoms fmax->{r.fmax:.4f} "
                  f"({'CONV' if r.converged else 'NOT'}) it={r.iterations} E={e:.6f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        return dict(maps=maps, syms=syms, energy=e, pos={k: x[i] for i, k in enumerate(maps)})

    sil = relax("silanol", SILANOL)
    ring = relax("ring", RING)

    def place(fa, fb, contacts, d0=3.60, n_start=64, seed=11):
        posA = np.array([fa["pos"][k] for k in fa["maps"]])
        posB0 = np.array([fb["pos"][k] for k in fb["maps"]])
        posB0 = posB0 - posB0.mean(axis=0)
        iA = [fa["maps"].index(a) for a, _ in contacts]
        iB = [fb["maps"].index(b) for _, b in contacts]
        rmin = 0.85 * (np.array([VDW[s] for s in fa["syms"]])[:, None]
                       + np.array([VDW[s] for s in fb["syms"]])[None, :])
        ctr = posA[iA].mean(axis=0)
        v = ctr - posA.mean(axis=0)
        nrm = np.linalg.norm(v)
        aim = ctr + 3.0 * (v / nrm if nrm > 1e-8 else np.array([0., 0., 1.]))
        rng = np.random.default_rng(seed)

        def unpack(p):
            return posB0 @ Rotation.from_rotvec(p[3:]).as_matrix().T + p[:3]

        def obj(p):
            pB = unpack(p)
            d = np.linalg.norm(posA[:, None, :] - pB[None, :, :], axis=-1)
            e = 10.0 * np.sum((d[iA, iB] - d0) ** 2)
            viol = np.maximum(0.0, rmin - d)
            viol[iA, iB] = 0.0
            return e + 5.0 * np.sum(viol ** 2)

        best = None
        for _ in range(n_start):
            p0 = np.concatenate([aim + rng.normal(0, 0.8, 3), rng.normal(0, 2.0, 3)])
            r = minimize(obj, p0, method="L-BFGS-B")
            pB = unpack(r.x)
            d = np.linalg.norm(posA[:, None, :] - pB[None, :, :], axis=-1)
            dm = d.copy()
            dm[iA, iB] = np.inf
            score = (r.fun, -float(dm.min()))
            if best is None or score < best[0]:
                best = (score, pB)
        return best[1]

    CK2 = f"{SCR}/endpoints.npz"
    s2 = dict(np.load(CK2, allow_pickle=True)) if os.path.exists(CK2) else {}

    if "x_react" not in s2:
        # PRIMARY contact only: O13 -> Si10 (rxn-6 lesson; O13-H18 are bonded to each other)
        posB = place(sil, ring, [(13, 10)], d0=3.60)
        allpos = dict(sil["pos"])
        allpos.update({k: posB[i] for i, k in enumerate(ring["maps"])})
        maps = sorted(allpos)
        assert maps == list(range(1, 34)), f"map coverage broken: {maps}"
        sym_of = dict(zip(sil["maps"], sil["syms"])) | dict(zip(ring["maps"], ring["syms"]))
        syms = tuple(sym_of[k] for k in maps)
        x0 = np.array([allpos[k] for k in maps]).reshape(-1)
        pes = CachedDFTPES(syms, cfg, be, max_cache=4096)
        r = fire_minimize(pes, x0, fmax_tol=0.005, max_iter=300)
        e_sep = sil["energy"] + ring["energy"]
        bind = (r.energy - e_sep) * EV
        print(f"react: fmax->{r.fmax:.4f} ({'CONV' if r.converged else 'NOT'}) it={r.iterations}  "
              f"BINDING = {bind:+.3f} eV ({'OK' if -0.6 < bind < 0.05 else 'OUT OF RANGE'})",
              flush=True)
        s2["x_react"] = r.x
        s2["e_react"] = r.energy
        s2["esep"] = e_sep
        s2["syms"] = np.array(syms)
        np.savez(CK2, **s2)
    syms = tuple(s2["syms"].tolist())

    if "x_prod" not in s2:
        maps_p, syms_p, x0p = embed_mapped(PRODUCT)
        assert maps_p == list(range(1, 34)) and syms_p == syms
        pes = CachedDFTPES(syms_p, cfg, be, max_cache=4096)
        r = fire_minimize(pes, x0p.reshape(-1), fmax_tol=0.005, max_iter=400)
        p = r.x.reshape(33, 3)
        dd = lambda a, b: float(np.linalg.norm(p[a-1]-p[b-1]))
        print(f"prod: fmax->{r.fmax:.4f} ({'CONV' if r.converged else 'NOT'}) it={r.iterations}",
              flush=True)
        print(f"  ring open? C1-Si10={dd(1,10):.3f} (>2.5)  Si10-O13={dd(10,13):.3f} (<2.0)  "
              f"C1-H18={dd(1,18):.3f} (<1.3)", flush=True)
        assert dd(1, 10) > 2.5 and dd(10, 13) < 2.0 and dd(1, 18) < 1.3, "product connectivity gate"
        s2["x_prod"] = r.x
        s2["e_prod"] = r.energy
        np.savez(CK2, **s2)

    e_react, e_prod, e_sep = float(s2["e_react"]), float(s2["e_prod"]), float(s2["esep"])
    bind = (e_react - e_sep) * EV
    print(f"\nendpoints: binding {bind:+.3f} eV | rxn(complex->prod) {(e_prod-e_react)*EV:+.2f} eV "
          f"| rxn(sep->prod) {(e_prod-e_sep)*EV:+.2f} eV", flush=True)
    if not (-0.6 < bind < 0.05):
        raise SystemExit(f"ENDPOINT ACCEPTANCE FAILED (binding {bind:+.3f} eV)")

    # drive: forming bonds only, ring free
    base = CachedDFTPES(syms, cfg, be, max_cache=8192)
    PAIRS = [(13, 10), (1, 18)]
    ALL = [(13, 10), (1, 18), (1, 10), (13, 18)]
    p0 = s2["x_react"].reshape(33, 3)
    pp = s2["x_prod"].reshape(33, 3)
    START = [float(np.linalg.norm(p0[a-1]-p0[b-1])) for a, b in PAIRS]
    END = [float(np.linalg.norm(pp[a-1]-pp[b-1])) for a, b in PAIRS]
    K = 8.0

    class Restrained:
        def __init__(self, pes, pairs, targets, k):
            self.pes = pes
            self.idx = [(a-1, b-1) for a, b in pairs]
            self.t = list(targets)
            self.k = k

        def _terms(self, x):
            p = np.asarray(x, float).reshape(-1, 3)
            return [(i, j, p[i]-p[j], float(np.linalg.norm(p[i]-p[j])), t)
                    for (i, j), t in zip(self.idx, self.t)]

        def energy(self, x):
            e = float(self.pes.energy(x))
            for _, _, _, d, t in self._terms(x):
                e += 0.5 * self.k * (d - t) ** 2
            return e

        def gradient(self, x):
            g = np.asarray(self.pes.gradient(x), float).copy().reshape(-1, 3)
            for i, j, v, d, t in self._terms(x):
                u = v / d
                g[i] += self.k * (d - t) * u
                g[j] -= self.k * (d - t) * u
            return g.reshape(-1)

    def rep(x):
        p = x.reshape(-1, 3)
        return {f"{a}-{b}": round(float(np.linalg.norm(p[a-1]-p[b-1])), 3) for a, b in ALL}

    CK3 = f"{SCR}/drive.npz"
    s3 = dict(np.load(CK3, allow_pickle=True)) if os.path.exists(CK3) else {}
    s3["syms"] = np.array(syms)
    N = 13
    x = s2["x_react"].copy()
    print(f"\ndrive: {N} pts, O13-Si10 {START[0]:.2f}->{END[0]:.2f}, C1-H18 {START[1]:.2f}->{END[1]:.2f}; "
          f"ring C1-Si10 FREE", flush=True)
    print("  (report: O13-Si10 f, C1-H18 f, C1-Si10 b[ring], O13-H18 b)", flush=True)
    for n in range(N):
        f = n / (N - 1)
        tgt = [a + f * (b - a) for a, b in zip(START, END)]
        if f"x_{n}" in s3:
            x = s3[f"x_{n}"]
            print(f"[{n}] checkpoint dE={(float(s3['e_%d'%n])-e_react)*EV:+.3f}", flush=True)
            continue
        r = fire_minimize(Restrained(base, PAIRS, tgt, K), x, fmax_tol=0.01, max_iter=200)
        x = r.x
        e_true = float(base.energy(x))
        s3[f"x_{n}"] = x
        s3[f"e_{n}"] = e_true
        np.savez(CK3, **s3)
        print(f"[{n}] dE={(e_true-e_react)*EV:+.3f} eV  {rep(x)}  fmax->{r.fmax:.4f} "
              f"it={r.iterations} ({time.time()-t0:.0f}s)", flush=True)

    es = np.array([float(s3[f"e_{n}"]) for n in range(N)])
    top = int(np.argmax(es))
    print(f"\nbarrier top: point {top}, dE={(es[top]-e_react)*EV:+.3f} eV  {rep(s3['x_%d'%top])}",
          flush=True)
    np.savez(f"{SCR}/ts_guess.npz", x=s3[f"x_{top}"], syms=np.array(syms), e=es[top],
             e_react=e_react, e_prod=e_prod, top=top)
    print(f"TOTAL {time.time()-t0:.0f}s", flush=True)
