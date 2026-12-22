"""Endpoint construction: mapped SMILES to a relaxed, accepted reactant/product complex.

Endpoints are a **deliverable, not an intermediate**. Every barrier divides by one, and one
reaction in this project had its endpoint geometry never saved, which made its published barrier
impossible to reproduce or correct. Anything a shipped number divides by gets archived.

Three rules, each measured:

* Embed each fragment **separately**. A multi-fragment SMILES embedded as one conformer relaxes the
  fragments into each other's volume.
* Relax to a tolerance **tighter than the residual of the input** — 0.005, not 0.03. At 0.03 the
  optimiser exits after one step and the "binding energy" is placement noise; the difference between
  the two tolerances reached 0.12 eV, larger than the binding energy being measured.
* Accept on binding energy in (-0.6, +0.05) eV. Outside that the placement, not the chemistry, is
  being measured.

A caution the audit paid for: the reactant "complex" of two large molecules is a manifold of
near-degenerate van der Waals basins (three certified within 0.044 eV for one reaction), so a
complex-referenced barrier is not uniquely defined at the 0.05 eV level. Prefer separated reactants
as the reference; this module reports both.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tsfind.geometry import EV

#: van der Waals radii (A) used only to keep the rigid-body placement out of atomic overlap.
VDW = {"H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
       "Si": 2.10, "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98}

BINDING_WINDOW = (-0.6, 0.05)
RELAX_FMAX = 0.005


@dataclass
class Endpoint:
    x: np.ndarray
    energy: float                  # complex, Hartree
    energy_separated: float        # sum of relaxed fragments, Hartree
    binding_eV: float
    converged: bool
    accepted: bool


def embed_fragment(smiles: str, seed: int = 7):
    """ETKDG embed + MMFF cleanup of one mapped fragment. Returns (map numbers, symbols, coords)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        raise ValueError(f"RDKit could not parse {smiles!r}")
    Chem.SanitizeMol(mol)
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError(f"ETKDG failed to embed {smiles!r}")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    conf = mol.GetConformer()
    by_map = {}
    for atom in mol.GetAtoms():
        n = atom.GetAtomMapNum()
        if n == 0:
            raise ValueError(f"unmapped atom in {smiles!r}")
        p = conf.GetAtomPosition(atom.GetIdx())
        by_map[n] = (atom.GetSymbol(), np.array([p.x, p.y, p.z]))
    maps = sorted(by_map)
    return maps, tuple(by_map[k][0] for k in maps), np.array([by_map[k][1] for k in maps])


def place_fragments(frag_a, frag_b, contacts, *, d0: float = 3.60, n_start: int = 64,
                    seed: int = 11):
    """Rigid-body placement of B against A with the reacting pairs facing at ~`d0` A.

    Multi-start because the objective (contacts at d0, no van der Waals overlap) is not convex; the
    best of `n_start` L-BFGS runs is kept, scored by objective then by worst non-contact clearance.
    """
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation

    pos_a = np.array([frag_a["pos"][k] for k in frag_a["maps"]])
    pos_b0 = np.array([frag_b["pos"][k] for k in frag_b["maps"]])
    pos_b0 = pos_b0 - pos_b0.mean(axis=0)
    ia = [frag_a["maps"].index(a) for a, _ in contacts]
    ib = [frag_b["maps"].index(b) for _, b in contacts]
    rmin = 0.85 * (np.array([VDW.get(s, 1.7) for s in frag_a["syms"]])[:, None]
                   + np.array([VDW.get(s, 1.7) for s in frag_b["syms"]])[None, :])
    centre = pos_a[ia].mean(axis=0)
    v = centre - pos_a.mean(axis=0)
    nrm = np.linalg.norm(v)
    aim = centre + 3.0 * (v / nrm if nrm > 1e-8 else np.array([0.0, 0.0, 1.0]))
    rng = np.random.default_rng(seed)

    def unpack(p):
        return pos_b0 @ Rotation.from_rotvec(p[3:]).as_matrix().T + p[:3]

    def objective(p):
        pb = unpack(p)
        d = np.linalg.norm(pos_a[:, None, :] - pb[None, :, :], axis=-1)
        pull = 10.0 * np.sum((d[ia, ib] - d0) ** 2)
        clash = np.maximum(0.0, rmin - d)
        clash[ia, ib] = 0.0
        return pull + 5.0 * np.sum(clash ** 2)

    best = None
    for _ in range(n_start):
        p0 = np.concatenate([aim + rng.normal(0, 0.8, 3), rng.normal(0, 2.0, 3)])
        res = minimize(objective, p0, method="L-BFGS-B")
        pb = unpack(res.x)
        d = np.linalg.norm(pos_a[:, None, :] - pb[None, :, :], axis=-1)
        off = d.copy()
        off[ia, ib] = np.inf
        score = (res.fun, -float(off.min()))
        if best is None or score < best[0]:
            best = (score, pb, float(off.min()), d[ia, ib].copy())
    return best[1], best[2], best[3]


def build_endpoints(pes_factory, rx, *, checkpoint=None, log=print) -> dict[str, Endpoint]:
    """Build and accept both endpoints. `pes_factory(symbols)` returns a reference-level PES."""
    from atomistic_foundation.saddle.minimize import fire_minimize

    left, right = rx.smiles.split(">>")
    sides = {"react": (left.split("."), rx.forming), "prod": (right.split("."), rx.breaking)}
    out: dict[str, Endpoint] = {}

    for side, (frag_smiles, contact_pairs) in sides.items():
        if len(frag_smiles) == 1:
            # A+B -> C topology: the product is one molecule. No placement, no binding energy --
            # embed, relax, accept on convergence alone.
            maps, syms, x0 = embed_fragment(frag_smiles[0])
            if maps != list(range(1, rx.n_atoms + 1)):
                raise ValueError(f"{rx.name}/{side}: atom map coverage broken")
            cached = checkpoint.get(f"endpoint_{side}") if checkpoint else None
            if cached is not None:
                x, e, conv = cached, float(checkpoint.get(f"endpoint_{side}_e")), True
            else:
                res = fire_minimize(pes_factory(syms), x0.reshape(-1), fmax_tol=RELAX_FMAX,
                                    max_iter=600)
                x, e, conv = res.x, float(res.energy), bool(res.converged)
                if checkpoint:
                    checkpoint.put(f"endpoint_{side}", x, f"endpoint_{side}_e", e)
            log(f"  {side}: single molecule, fmax->{RELAX_FMAX} "
                f"({'converged' if conv else 'NOT converged'}), E={e:.6f}")
            out[side] = Endpoint(x=x, energy=e, energy_separated=e, binding_eV=0.0,
                                 converged=conv, accepted=conv)
            continue
        if len(frag_smiles) != 2:
            raise NotImplementedError(
                f"{rx.name}: {side} side has {len(frag_smiles)} fragments; the placement search "
                "currently handles one- and two-fragment sides only")
        frags = []
        for i, smi in enumerate(frag_smiles):
            maps, syms, x0 = embed_fragment(smi)
            key = f"frag_{side}_{i}"
            cached = checkpoint.get(f"{key}_x") if checkpoint else None
            if cached is not None:
                x, e = np.asarray(cached).reshape(-1, 3), float(checkpoint.get(f"{key}_e"))
            else:
                res = fire_minimize(pes_factory(syms), x0.reshape(-1), fmax_tol=RELAX_FMAX,
                                    max_iter=400)
                x, e = res.x.reshape(-1, 3), float(res.energy)
                if checkpoint:
                    checkpoint.put(f"{key}_x", res.x, f"{key}_e", e)
                log(f"  {side} fragment {i}: {len(maps)} atoms, fmax->{res.fmax:.4f}"
                    f"{'' if res.converged else ' (NOT converged)'}, E={e:.6f}")
            frags.append(dict(maps=maps, syms=syms, energy=e,
                              pos={k: x[j] for j, k in enumerate(maps)}))

        # Orient the two fragments so the bonds that will CHANGE are the ones facing each other.
        contacts = [(a, b) if a in frags[0]["maps"] else (b, a) for a, b in contact_pairs]
        contacts = [(a, b) for a, b in contacts if a in frags[0]["maps"] and b in frags[1]["maps"]]
        if not contacts:
            raise ValueError(f"{rx.name}/{side}: no changing bond spans the two fragments")
        pos_b, gap, dc = place_fragments(frags[0], frags[1], contacts)
        log(f"  {side}: placed with {gap:.2f} A clearance, contacts "
            + ", ".join(f"{a}-{b}={v:.2f}" for (a, b), v in zip(contacts, dc)))

        allpos = dict(frags[0]["pos"])
        allpos.update({k: pos_b[i] for i, k in enumerate(frags[1]["maps"])})
        maps = sorted(allpos)
        if maps != list(range(1, rx.n_atoms + 1)):
            raise ValueError(f"{rx.name}/{side}: atom map coverage broken")
        sym_of = dict(zip(frags[0]["maps"], frags[0]["syms"]))
        sym_of.update(dict(zip(frags[1]["maps"], frags[1]["syms"])))
        syms = tuple(sym_of[k] for k in maps)
        x0 = np.array([allpos[k] for k in maps]).reshape(-1)

        cached = checkpoint.get(f"endpoint_{side}") if checkpoint else None
        if cached is not None:
            x, e = cached, float(checkpoint.get(f"endpoint_{side}_e"))
            conv = True
        else:
            res = fire_minimize(pes_factory(syms), x0, fmax_tol=RELAX_FMAX, max_iter=300)
            x, e, conv = res.x, float(res.energy), bool(res.converged)
            if checkpoint:
                checkpoint.put(f"endpoint_{side}", x, f"endpoint_{side}_e", e)

        e_sep = frags[0]["energy"] + frags[1]["energy"]
        binding = (e - e_sep) * EV
        accepted = BINDING_WINDOW[0] < binding < BINDING_WINDOW[1]
        log(f"  {side}: binding {binding:+.3f} eV "
            f"({'accepted' if accepted else 'OUT OF WINDOW ' + str(BINDING_WINDOW)})"
            f"{'' if conv else '  (relaxation NOT converged)'}")
        out[side] = Endpoint(x=x, energy=e, energy_separated=e_sep, binding_eV=binding,
                             converged=conv, accepted=accepted)
    return out
