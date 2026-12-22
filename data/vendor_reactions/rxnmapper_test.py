"""Can RXNMapper recover the vendor's atom mappings on Si chemistry?

Ground truth: the four vendor-supplied mappings. Test: strip maps -> canonical SMILES -> RXNMapper
-> derive (broken, formed) bond sets -> compare with the vendor's as UNORDERED sets of
element-pair bond changes anchored by connectivity (map numbers may legitimately differ; the
chemistry must not).

Pre-registered: success = 4/4 recovered bond changes; anything less is reported per-reaction.
Risk stated upfront: RXNMapper is trained on USPTO organic patents; chlorosilane/siloxane chemistry
is out-of-distribution for it.
"""
import json
from rdkit import Chem


def parse_side(smi):
    m = Chem.MolFromSmiles(smi, sanitize=False)
    Chem.SanitizeMol(m)
    out = {}
    for a in m.GetAtoms():
        mn = a.GetAtomMapNum()
        out[mn] = (a.GetSymbol(), {n.GetAtomMapNum() for n in a.GetNeighbors()})
    return out


def bond_changes(rxn_smi):
    """(broken, formed) as frozensets of map-number pairs + a symbol-labeled form."""
    rs, ps = rxn_smi.split(">>")
    R, P = parse_side(rs), parse_side(ps)
    broken, formed = set(), set()
    for k in R:
        if k not in P:
            continue
        for j in R[k][1] - P[k][1]:
            broken.add(frozenset((k, j)))
        for j in P[k][1] - R[k][1]:
            formed.add(frozenset((k, j)))
    lab = lambda pairs, M: sorted("-".join(sorted(M[q][0] for q in p)) for p in pairs)
    return lab(broken, R), lab(formed, R)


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
        truth_b, truth_f = bond_changes(rxn["smiles"])
        rs, ps = rxn["smiles"].split(">>")
        unmapped = strip(rs) + ">>" + strip(ps)
        try:
            res = mapper.get_attention_guided_atom_maps([unmapped])[0]
            pred = res["mapped_rxn"]
            conf = res["confidence"]
            pred_b, pred_f = bond_changes(pred)
            ok = (pred_b == truth_b) and (pred_f == truth_f)
        except Exception as exc:
            pred_b = pred_f = [f"ERROR: {exc}"]
            conf, ok = 0.0, False
        n_ok += ok
        print(f"{key}: {'OK' if ok else 'MISMATCH'} (confidence {conf:.3f})", flush=True)
        print(f"  truth : break {truth_b}  form {truth_f}", flush=True)
        if not ok:
            print(f"  rxnmap: break {pred_b}  form {pred_f}", flush=True)
    print(f"\nRESULT: {n_ok}/4 vendor mappings recovered", flush=True)
