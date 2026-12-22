"""P10: can ANY candidate surface rank our certified TS conformers? (torch/xtb only, zero DFT)

The measured bottleneck (2026-08-06): the NN ensemble stage's screen transfers but its RANKING does
not -- NN barrier errors 0.1-0.4 eV exceed the 0.04-0.2 eV conformer gaps that decide a champion, so
DFT must certify every survivor and rxn 7's stage speedup is only ~7x instead of ~30x.

This is a pure ranking test on geometries whose DFT answer is already certified, so it costs nothing
and is decisive. Three surfaces, three questions:

  raw AIMNet2      -- is the ranking failure the BASE model's, or the Delta-correction's? If raw
                      ranks better than corrected, our own correction is what broke it (the same
                      shape as the curvature finding: the correction helps gradients, hurts the
                      rest).
  Delta-corrected  -- the incumbent, for reference.
  GFN2-xTB         -- the baseline DeePEST-OS (Nat. Commun. 2026, 10.1038/s41467-026-72945-0) builds
                      its Delta-model on. Physics-based, covers Si/Cl natively, and reported there to
                      generalize where neural MLPs fail in TS regions. If it ranks well it is a
                      drop-in replacement for AIMNet2 as our baseline -- and its element coverage is
                      why it matters here: DeePEST-OS itself is C,H,O,N,S,P,F,Cl,Br,I -- NO Si.

Metrics per surface: Spearman rank correlation against the certified DFT barriers, whether the true
champion is ranked first, and the max pairwise ranking error in eV. Also the label-free force probe
(at a certified stationary point the true force is zero, so |F| IS the error).
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import sys, json, time
import numpy as np
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch/study")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
RITS = f"{REPO}/.scratch/rits"
EV = 27.2114

CASES = {
    # certified TS conformers of ONE reaction: same composition, so this is a pure relative-energy
    # test with no atomic-baseline ambiguity.
    "rxn7": dict(ep=f"{REPO}/.scratch/rxn7v/endpoints.npz",
                 files={s: f"{RITS}/audit_rxn_ring_open_33_s{s}.npz" for s in (0, 1, 2, 3, 4)},
                 champ=0),
    "rxn6": dict(ep=f"{REPO}/.scratch/rxn6/endpoints.npz",
                 files={s: f"{RITS}/audit_rxn_ring6_elim_33_s{s}.npz" for s in (0, 1, 4)},
                 champ=4),
}


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return float(ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb)))


def report(name, case, xs, dft, energies, champ, forces=None):
    e = np.asarray(energies, float)
    e = (e - e.min()) * EV
    d = np.asarray(dft, float) - min(dft)
    order = np.argsort(e)
    rho = spearman(e, d)
    picked = order[0]
    # max pairwise error: how badly any two conformers' gap is misstated
    pw = max(abs((e[i] - e[j]) - (d[i] - d[j])) for i in range(len(e)) for j in range(i + 1, len(e)))
    print(f"  [{name}] rel. E (eV): " + "  ".join(f"s{s}:{v:+.3f}" for s, v in zip(xs, e)), flush=True)
    print(f"  [{name}] DFT        : " + "  ".join(f"s{s}:{v:+.3f}" for s, v in zip(xs, d)), flush=True)
    print(f"  [{name}] rank order {[xs[i] for i in order]} vs DFT {[xs[i] for i in np.argsort(d)]}"
          f" | Spearman {rho:+.2f} | champion {'HIT' if xs[picked] == champ else 'MISS'}"
          f" | max pair err {pw:.3f} eV", flush=True)
    if forces is not None:
        print(f"  [{name}] |F| at the certified saddles (Ha/A, true value 0): "
              + "  ".join(f"s{s}:{f:.4f}" for s, f in zip(xs, forces)), flush=True)
    return dict(surface=name, case=case, rel=e.tolist(), dft=d.tolist(), spearman=rho,
                champion_hit=bool(xs[picked] == champ), max_pair_err=float(pw),
                fmax=(list(map(float, forces)) if forces is not None else None))


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    surfaces = sys.argv[1:] or ["raw", "delta", "gfn2"]

    for case, cfg in CASES.items():
        ep = np.load(cfg["ep"], allow_pickle=True)
        syms = tuple(ep["syms"].tolist())
        xs, geoms, dft = [], [], []
        for s, f in cfg["files"].items():
            d = np.load(f, allow_pickle=True)
            if "x" not in d.files:
                continue
            xs.append(s)
            geoms.append(np.asarray(d["x"], float).reshape(-1))
            dft.append(float(d["bar"]))
        print(f"\n===== {case}: {len(xs)} certified conformers, {len(syms)} atoms; "
              f"DFT champion s{cfg['champ']} =====", flush=True)

        if "raw" in surfaces or "delta" in surfaces:
            import torch
            from p4a_eval import CorrectedPES
            from aimnet2calc import AIMNet2Calculator
            from atomistic_foundation.model.pes_model import PESModel
            DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            mpath, scale = ((f"{OUT}/delta_hs32.pt", -0.0062) if case == "rxn7"
                            else (f"{OUT}/delta_fold_rxn6.pt", -0.00896989526831922))
            model = PESModel(hidden_scalars=32).to(DEV)
            model.load_state_dict(torch.load(mpath, map_location=DEV))
            model.eval()
            calc = AIMNet2Calculator("aimnet2")
            for tag, sc in (("raw AIMNet2", 0.0), ("AIMNet2+Delta", scale)):
                if (tag.startswith("raw") and "raw" not in surfaces) or \
                   (tag.endswith("Delta") and "delta" not in surfaces):
                    continue
                pes = CorrectedPES(calc, model, syms, DEV, scale=sc)
                es = [pes.energy(x) for x in geoms]
                fs = [float(np.abs(np.asarray(pes.gradient(x)).reshape(-1, 3)).max()) for x in geoms]
                rows.append(report(tag, case, xs, dft, es, cfg["champ"], fs))

        if "omol" in surfaces:
            # OMol25 (wB97M-V/def2-TZVPD, 83 elements incl. Si/Cl, trained with conformers and
            # reactive structures). Gated on HuggingFace: needs `hf auth login` on this machine.
            for mname in ("uma-s-1p1", "esen-sm-conserving-all-omol"):
                try:
                    from ase import Atoms
                    from fairchem.core import FAIRChemCalculator, pretrained_mlip
                    unit = pretrained_mlip.get_predict_unit(mname, device="cuda")
                    try:
                        fcalc = FAIRChemCalculator(unit, task_name="omol")
                    except TypeError:
                        fcalc = FAIRChemCalculator(unit)
                    es, fs = [], []
                    for x in geoms:
                        a = Atoms(symbols=list(syms), positions=x.reshape(-1, 3))
                        a.info["charge"], a.info["spin"] = 0, 1
                        a.calc = fcalc
                        es.append(float(a.get_potential_energy()) / EV)      # eV -> Ha
                        fs.append(float(np.abs(a.get_forces()).max()) / EV)
                    rows.append(report(mname, case, xs, dft, es, cfg["champ"], fs))
                except Exception as e:
                    print(f"  [{mname}] unavailable: {type(e).__name__}: {str(e)[:220]}", flush=True)

        if "gfn2" in surfaces:
            try:
                from tblite.interface import Calculator as TBCalc
                from ase.data import atomic_numbers
                nums = np.array([atomic_numbers[s] for s in syms])
                es, fs = [], []
                for x in geoms:
                    c = TBCalc("GFN2-xTB", nums, x.reshape(-1, 3) / 0.529177210903)
                    c.set("verbosity", 0)
                    r = c.singlepoint()
                    es.append(float(r.get("energy")))
                    g = np.asarray(r.get("gradient")) * 0.529177210903      # Ha/Bohr -> Ha/A
                    fs.append(float(np.abs(g).max()))
                rows.append(report("GFN2-xTB", case, xs, dft, es, cfg["champ"], fs))
            except Exception as e:
                print(f"  [GFN2-xTB] unavailable: {type(e).__name__}: {str(e)[:200]}", flush=True)

    json.dump(rows, open(f"{OUT}/p10_rank_result.json", "w"), indent=1, default=float)
    print(f"\n=========== SUMMARY (champion hit / Spearman / max pair err) ===========", flush=True)
    for r in rows:
        print(f"  {r['case']:5s} {r['surface']:14s} "
              f"{'HIT ' if r['champion_hit'] else 'MISS'}  rho={r['spearman']:+.2f}  "
              f"err={r['max_pair_err']:.3f} eV", flush=True)
    print(f"DONE {time.time()-t0:.0f}s (zero DFT)", flush=True)
