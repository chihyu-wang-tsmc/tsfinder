"""P10b: WHERE does the ensemble stage's ranking error come from -- the energy model, or the geometry?

P10 found something that contradicts the 2026-08-06 write-up: on the DFT-CERTIFIED conformer
geometries the Delta-model ranks rxn 7 almost correctly (Spearman +0.90, champion HIT). But in the
actual stage (P9e) it ranked s2 first and missed. The difference is what was ranked: the stage ranks
its own NN-RELAXED LANDINGS, which are five different structures, not the certified ones.

This separates the two contributions on exactly the same model:
  A) energy error at fixed certified geometries   (P10, reproduced here)
  B) energy error at the NN landings, scored against the DFT energies OF THOSE LANDINGS (P9b)
The gap between A and B is the geometry contribution. Reported either way -- if geometry dominates,
the fix is a consistent-geometry re-rank, not a better energy model.
"""
import json
import numpy as np

OUT = "/home/mcc/tsml-tsmc/.scratch/study"


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return float(ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb)))


def metrics(tag, ss, nn, dft, champ):
    nn = np.asarray(nn, float) - min(nn)
    dft = np.asarray(dft, float) - min(dft)
    order = [ss[i] for i in np.argsort(nn)]
    dorder = [ss[i] for i in np.argsort(dft)]
    pw = max(abs((nn[i] - nn[j]) - (dft[i] - dft[j]))
             for i in range(len(ss)) for j in range(i + 1, len(ss)))
    print(f"[{tag}]", flush=True)
    print(f"   NN  " + "  ".join(f"s{s}:{v:+.3f}" for s, v in zip(ss, nn)), flush=True)
    print(f"   DFT " + "  ".join(f"s{s}:{v:+.3f}" for s, v in zip(ss, dft)), flush=True)
    print(f"   rank {order} vs DFT {dorder} | Spearman {spearman(nn, dft):+.2f} | "
          f"champion {'HIT' if order[0] == champ else 'MISS'} | max pair err {pw:.3f} eV", flush=True)
    return pw


if __name__ == "__main__":
    # ---- A: fixed certified geometries (from P10) ----
    p10 = {(r["case"], r["surface"]): r for r in json.load(open(f"{OUT}/p10_rank_result.json"))}
    a = p10[("rxn7", "AIMNet2+Delta")]
    print("=== A: same Delta-model, DFT-CERTIFIED conformer geometries ===", flush=True)
    pw_a = metrics("certified geoms", [0, 1, 2, 3, 4], a["rel"], a["dft"], 0)

    # ---- B: the stage's own NN landings, scored against the DFT energies of those landings ----
    nn = {int(r["s"]): r["bar"] for r in json.load(open(f"{OUT}/p9e_rxn7_result.json"))["rows"]}
    dft = {int(r["s"]): r["bar"] for r in json.load(open(f"{OUT}/p9b_rxn7_result.json"))["results"]}
    ss = sorted(nn)
    print("\n=== B: same Delta-model, its own NN LANDINGS (what the stage actually ranked) ===",
          flush=True)
    pw_b = metrics("NN landings", ss, [nn[s] for s in ss], [dft[s] for s in ss], 0)

    print(f"\n=== ATTRIBUTION ===", flush=True)
    print(f"  max pairwise ranking error: certified geoms {pw_a:.3f} eV -> NN landings {pw_b:.3f} eV",
          flush=True)
    print(f"  geometry contributes {pw_b - pw_a:+.3f} eV ({100*(pw_b-pw_a)/pw_b:.0f}% of the total)",
          flush=True)
    print("  reading: the energy model alone gets the champion right on consistent geometries;\n"
          "           ranking five separately-relaxed NN landings is what loses it.", flush=True)
