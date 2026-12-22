"""P0: mine every byproduct geometry/label in .scratch into one manifest + consolidated dataset.

Gate G1: >= 300 labelled (x, E, G) triplets across rxns 4/5/6. rxn 7 data goes to a TEST-ONLY pool
(holdout discipline -- pre-registered). Points with geometry but no gradient become relabel
candidates, listed with region tags so P2 can decide if coverage needs them.

Thinning: consecutive points in a stored sequence (drive paths, NEB bands) are correlated; sequences
are taken whole here (they are short, <= 20 points) but tagged with their source so training can
weight or thin. Nothing is silently dropped: every source file inspected is listed in the manifest
with what was taken and why not.
"""
import os, glob, json, time
import numpy as np

REPO = "/home/mcc/tsml-tsmc"
SCR = f"{REPO}/.scratch"
OUT = f"{SCR}/study"
os.makedirs(OUT, exist_ok=True)

# composition signatures (element counts) per reaction, from the canonical endpoint files
def sig_of(syms):
    from collections import Counter
    return tuple(sorted(Counter(syms).items()))

REF = {}
for rxn, ep in (("rxn5", f"{SCR}/rxn5/endpoints.npz"), ("rxn6", f"{SCR}/rxn6/endpoints.npz"),
                ("rxn7", f"{SCR}/rxn7v/endpoints.npz")):
    d = np.load(ep, allow_pickle=True)
    REF[rxn] = (tuple(d["syms"].tolist()), sig_of(d["syms"].tolist()))
d4 = np.load(f"{REPO}/docs/results/data/rxn4_ts_rotor.npz", allow_pickle=True)
REF["rxn4"] = (tuple(d4["syms"].tolist()), sig_of(d4["syms"].tolist()))
SIG2RXN = {}
for r, (s, g) in REF.items():
    SIG2RXN.setdefault(g, r)   # rxn6/rxn7 share composition! disambiguate by file path below.

NATOMS = {r: len(s) for r, (s, g) in REF.items()}
print("compositions:", {r: NATOMS[r] for r in REF},
      "| rxn6==rxn7 composition:", REF["rxn6"][1] == REF["rxn7"][1], flush=True)


def rxn_of(path, syms):
    """Assign a reaction by path hints first (rxn6 vs rxn7 share a composition), else by signature."""
    p = path.lower()
    for tag, r in (("rxn7", "rxn7"), ("rxn7v", "rxn7"), ("rxn6", "rxn6"), ("rxn5", "rxn5"),
                   ("rxn4", "rxn4"), ("ring6_elim", "rxn6"), ("ring_open_33", "rxn7"),
                   ("ring4_open", "rxn5"), ("acyclic_26", "rxn4")):
        if tag in p:
            return r
    g = sig_of(syms)
    return SIG2RXN.get(g)


labelled = []      # dicts: rxn, source, key, x, e, g
geom_only = []     # dicts: rxn, source, key, x (relabel candidates)
manifest = []      # per-file audit trail

def natoms_guess(arr):
    n = arr.size // 3
    return n if arr.size % 3 == 0 else None

def try_take(path, d, xkey, ekey, gkey, syms, note=""):
    x = np.asarray(d[xkey], float).reshape(-1)
    if natoms_guess(x) != len(syms):
        return False
    if ekey and gkey and ekey in d.files and gkey in d.files:
        labelled.append(dict(rxn=rxn_of(path, syms), source=os.path.relpath(path, SCR), key=xkey,
                             x=x, e=float(np.asarray(d[ekey]).flat[0]),
                             g=np.asarray(d[gkey], float).reshape(-1), note=note))
        return True
    geom_only.append(dict(rxn=rxn_of(path, syms), source=os.path.relpath(path, SCR), key=xkey,
                          x=x, note=note))
    return True


t0 = time.time()
files = sorted(set(glob.glob(f"{SCR}/**/*.npz", recursive=True)
                   + glob.glob(f"{REPO}/docs/results/data/*.npz")))
for path in files:
    if "/study/" in path or "/rits/.venv" in path:
        continue
    try:
        d = np.load(path, allow_pickle=True)
    except Exception as e:
        manifest.append((os.path.relpath(path, REPO), f"UNREADABLE: {e}"))
        continue
    keys = set(d.files)
    taken_l, taken_g = len(labelled), len(geom_only)

    # 1) gate0-style datasets: X (N, 3n), E (N,), G (N, 3n), syms
    if {"X", "E", "G", "syms"} <= keys:
        syms = tuple(d["syms"].tolist())
        X, E, G = np.asarray(d["X"], float), np.asarray(d["E"], float), np.asarray(d["G"], float)
        r = rxn_of(path, syms)
        for i in range(len(X)):
            labelled.append(dict(rxn=r, source=os.path.relpath(path, SCR), key=f"X[{i}]",
                                 x=X[i].reshape(-1), e=float(E[i]), g=G[i].reshape(-1),
                                 note="gate0"))
        manifest.append((os.path.relpath(path, REPO), f"dataset: {len(X)} labelled ({r})"))
        continue

    # 2) find a syms vector to anchor composition
    syms = tuple(d["syms"].tolist()) if "syms" in keys else None
    if syms is None:
        # try to infer from any x-like key by size against known compositions
        for k in keys:
            a = np.asarray(d[k])
            if a.dtype.kind == "f" and a.ndim <= 2 and a.size % 3 == 0:
                n = a.reshape(-1).size // 3 if a.ndim == 1 else a.shape[-1] // 3
                cands = [r for r, m in NATOMS.items() if m == n]
                if len(set(cands) - {"rxn6", "rxn7"}) == 1 or cands:
                    r_hint = rxn_of(path, [])
                    if r_hint in cands or (r_hint is None and len(cands) == 1):
                        syms = REF[r_hint or cands[0]][0]
                        break
        if syms is None:
            manifest.append((os.path.relpath(path, REPO), f"skip: no syms, keys={sorted(keys)[:8]}"))
            continue

    # 3) per-key harvesting: x_k/e_k pairs (drive files), x_* singles, band arrays
    for k in sorted(keys):
        a = np.asarray(d[k])
        if a.dtype.kind not in "f":
            continue
        # sequence of geometries: (N, 3n) band
        if a.ndim == 2 and a.shape[1] == 3 * len(syms) and a.shape[0] > 1:
            for i in range(a.shape[0]):
                geom_only.append(dict(rxn=rxn_of(path, syms), source=os.path.relpath(path, SCR),
                                      key=f"{k}[{i}]", x=a[i].reshape(-1), note="band"))
            continue
        if a.size == 3 * len(syms) and (k.startswith("x") or k.startswith("X")):
            stem = k[1:].lstrip("_")     # x_3 -> 3 ; x_react -> react
            ek = None
            for cand in (f"e{k[1:]}", f"e_{stem}", f"E{k[1:]}"):
                if cand in keys and np.asarray(d[cand]).size == 1:
                    ek = cand
                    break
            gk = None
            for cand in (f"g{k[1:]}", f"g_{stem}", f"grad{k[1:]}"):
                if cand in keys and np.asarray(d[cand]).size == a.size:
                    gk = cand
                    break
            try_take(path, d, k, ek, gk, syms, note="single")
    n_l, n_g = len(labelled) - taken_l, len(geom_only) - taken_g
    if n_l or n_g:
        manifest.append((os.path.relpath(path, REPO), f"+{n_l} labelled, +{n_g} geom-only"))
    else:
        manifest.append((os.path.relpath(path, REPO), f"nothing usable, keys={sorted(keys)[:6]}"))

# ---- split by holdout discipline and report ----
def bucket(items):
    out = {}
    for it in items:
        out.setdefault(it["rxn"] or "UNASSIGNED", []).append(it)
    return out

bl, bg = bucket(labelled), bucket(geom_only)
print(f"\n=== P0 MINING RESULT ({time.time()-t0:.0f}s) ===", flush=True)
print(f"{'rxn':10} {'labelled(x,E,G)':>16} {'geom-only':>10}", flush=True)
for r in ("rxn4", "rxn5", "rxn6", "rxn7", "UNASSIGNED"):
    print(f"{r:10} {len(bl.get(r, [])):16d} {len(bg.get(r, [])):10d}", flush=True)

train_l = sum(len(bl.get(r, [])) for r in ("rxn4", "rxn5", "rxn6"))
print(f"\nGATE G1: {train_l} labelled training triplets (threshold 300) -> "
      f"{'PASS' if train_l >= 300 else 'FAIL'}", flush=True)
print(f"holdout rxn7: {len(bl.get('rxn7', []))} labelled (TEST-ONLY), "
      f"{len(bg.get('rxn7', []))} geom-only", flush=True)

# ---- persist ----
def pack(items, prefix):
    return {f"{prefix}_{i}_{f}": (it[f] if f in ("x", "g") else np.array(it[f]))
            for i, it in enumerate(items) for f in ("x", "e", "g") if f in it} | \
           {f"{prefix}_meta": np.array(json.dumps([{k: v for k, v in it.items()
                                                    if k in ("rxn", "source", "key", "note")}
                                                   for it in items]))}

np.savez(f"{OUT}/mined.npz",
         **pack([it for it in labelled if it["rxn"] in ("rxn4", "rxn5", "rxn6")], "train"),
         **pack(bl.get("rxn7", []), "test7"),
         **pack([it for it in geom_only if it["rxn"] in ("rxn4", "rxn5", "rxn6")], "cand"),
         **pack(bg.get("rxn7", []), "cand7"))
with open(f"{OUT}/p0_manifest.txt", "w") as f:
    for path, what in manifest:
        f.write(f"{path}: {what}\n")
print(f"\nwrote {OUT}/mined.npz and p0_manifest.txt ({len(manifest)} files audited)", flush=True)
print("DONE", flush=True)
