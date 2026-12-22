"""Round 2, fair test: RXNMapper maps heavy atoms (H's are implicit in canonical SMILES, so it
CANNOT map them — round 1's 0/4 was largely my test's construction). Completion: recover the H
transfer deterministically from per-heavy-atom H-count deltas, then compare the FULL bond-change
set against the vendor truth."""
import json
from rdkit import Chem


def heavy_info(smi):
    """map -> (symbol, neighbor-map-set, total H count) for heavy atoms of a mapped SMILES."""
    m = Chem.MolFromSmiles(smi, sanitize=False)
    Chem.SanitizeMol(m)
    out = {}
    for a in m.GetAtoms():
        if a.GetSymbol() == "H":
            continue
        mn = a.GetAtomMapNum()
        nb = {n.GetAtomMapNum() for n in a.GetNeighbors() if n.GetSymbol() != "H"}
        nH = a.GetTotalNumHs() + sum(1 for n in a.GetNeighbors() if n.GetSymbol() == "H")
        out[mn] = (a.GetSymbol(), nb, nH)
    return out


def full_changes(mapped_rxn):
    rs, ps = mapped_rxn.split(">>")
    R, P = heavy_info(rs), heavy_info(ps)
    broken, formed = [], []
    for k in R:
        if k not in P or k == 0:
            continue
        for j in R[k][1] - P[k][1]:
            if j in P:                       # count each heavy bond once via sorted pair
                broken.append("-".join(sorted((R[k][0], R[j][0])))) if k < j else None
        for j in P[k][1] - R[k][1]:
            if j in P:
                formed.append("-".join(sorted((R[k][0], P[j][0])))) if k < j else None
    donors = [k for k in R if k in P and P[k][2] < R[k][2]]
    accept = [k for k in R if k in P and P[k][2] > R[k][2]]
    for d in donors:
        broken.append("-".join(sorted((R[d][0], "H"))))
    for a in accept:
        formed.append("-".join(sorted((R[a][0], "H"))))
    return sorted(broken), sorted(formed)


def truth_changes(rxn_smi):
    # same analysis on the vendor mapping (explicit H's included via the same H-count route)
    return full_changes(rxn_smi)


def strip(smi):
    m = Chem.MolFromSmiles(smi, sanitize=False)
    Chem.SanitizeMol(m)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m)


if __name__ == "__main__":
    from rxnmapper import RXNMapper
    data = json.load(open("/home/mcc/tsml-tsmc/data/vendor_reactions/vendor_reactions.json"))
    mapper = RXNMapper()
    n_ok = 0
    for key, rxn in data["reactions"].items():
        tb, tf = truth_changes(rxn["smiles"])
        rs, ps = rxn["smiles"].split(">>")
        res = mapper.get_attention_guided_atom_maps([strip(rs) + ">>" + strip(ps)])[0]
        pb, pf = full_changes(res["mapped_rxn"])
        ok = (pb == tb) and (pf == tf)
        n_ok += ok
        print(f"{key}: {'OK' if ok else 'MISMATCH'} (conf {res['confidence']:.3f})", flush=True)
        print(f"  truth: break {tb} form {tf}", flush=True)
        if not ok:
            print(f"  pred : break {pb} form {pf}", flush=True)
    print(f"\nRESULT: {n_ok}/4 full bond-change sets recovered "
          f"(heavy atoms from RXNMapper + H transfer from H-count deltas)", flush=True)
