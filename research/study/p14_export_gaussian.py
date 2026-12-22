"""P14: export a Gaussian cross-verification package.

The vendor wants to re-verify our transition states in Gaussian. What they need is not just
coordinates: they need the settings that make the comparison meaningful, a stated expectation for
every number, and an honest list of the places where the two codes will legitimately disagree.

Level-of-theory compatibility, checked rather than assumed:

* **B3LYP matches.** PySCF's `b3lyp` resolves to libxc functional 402, for which `B3LYPG` is an
  alias -- the VWN_RPA (VWN3) form that Gaussian implements. Had we used PySCF's `b3lyp5` (VWN5)
  the absolute energies would differ from Gaussian by mHartrees.
* **D3(BJ) matches** Gaussian's `EmpiricalDispersion=GD3BJ`.
* **Density fitting does NOT match.** Our runs use RI/DF for the Coulomb term; Gaussian's default
  is conventional four-centre integrals. Absolute energies therefore differ; the differences
  largely cancel in a barrier but not exactly.
* **Grids differ by default.** `Int=UltraFine` is written into every route section so the
  comparison is against a fixed, stated grid rather than whichever default is in play.

Writes: geometries, .gjf inputs for three checks per reaction, and expected values.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/mcc/tsml-tsmc")

REPO = Path("/home/mcc/tsml-tsmc")
D = REPO / "docs/results/data"
RITS = REPO / ".scratch/rits"
OUT = REPO / "deliverable/gaussian-verification"
EV = 27.211386245988

ROUTE = "B3LYP/def2TZVP EmpiricalDispersion=GD3BJ Int=UltraFine SCF=Tight"

CASES = {
    "rxn4_acyclic_26": dict(
        label="reaction 4 - acyclic condensation (26 atoms)",
        ts=D / "rxn4_ts_s0_corrected.npz", ep=REPO / ".scratch/study/rxn4_endpoints_rebuilt.npz",
        basin=D / "rxn4_reactant_basin_certified.npz",
        monomers=[("silanol", D / "monomer_silanol_certified.npz"),
                  ("acyclic_substrate", D / "monomer_acyclic_certified.npz")]),
    "rxn5_ring4_open_27": dict(
        label="reaction 5 - four-ring opening (27 atoms)",
        ts=D / "rxn5_ts_s2_corrected.npz", ep=REPO / ".scratch/rxn5/endpoints.npz",
        basin=D / "rxn5_reactant_basin_certified.npz",
        monomers=[("silanol", D / "monomer_silanol_certified.npz"),
                  ("ring4_substrate", D / "monomer_ring4_certified.npz")]),
    "rxn_ring6_elim_33": dict(
        label="reaction 6 - six-ring + HCl elimination (33 atoms)",
        ts=D / "rxn6_ts_s4_certified.npz", ep=REPO / ".scratch/rxn6/endpoints.npz",
        basin=D / "rxn6_reactant_basin_certified.npz",
        monomers=[("silanol", D / "monomer_silanol_certified.npz"),
                  ("ring6_substrate", D / "monomer_ring6_certified.npz")]),
    "rxn_ring_open_33": dict(
        label="reaction 7 - six-ring opening (33 atoms)",
        ts=D / "rxn7v_ts_s0_corrected.npz", ep=REPO / ".scratch/rxn7v/endpoints.npz",
        basin=D / "rxn7_reactant_basin_certified.npz",
        monomers=[("silanol", D / "monomer_silanol_certified.npz"),
                  ("ring6_substrate", D / "monomer_ring6_certified.npz")]),
}


def coords_block(syms, x):
    p = np.asarray(x, float).reshape(-1, 3)
    return "\n".join(f" {s:2s} {r[0]:16.10f} {r[1]:16.10f} {r[2]:16.10f}" for s, r in zip(syms, p))


def gjf(path, title, route, syms, x, nproc=16, mem="32GB", charge=0, mult=1):
    path.write_text(
        f"%mem={mem}\n%nprocshared={nproc}\n%chk={path.stem}.chk\n"
        f"#p {route}\n\n{title}\n\n{charge} {mult}\n{coords_block(syms, x)}\n\n")


def write_xyz(path, syms, x, comment):
    p = np.asarray(x, float).reshape(-1, 3)
    path.write_text(f"{len(syms)}\n{comment}\n"
                    + "\n".join(f"{s:2s} {r[0]:14.8f} {r[1]:14.8f} {r[2]:14.8f}"
                                for s, r in zip(syms, p)) + "\n")


if __name__ == "__main__":
    freqs = {}
    fp = REPO / ".scratch/study/p13_freqs.json"
    if fp.exists():
        freqs = json.loads(fp.read_text())
    else:
        print("WARNING: p13_freqs.json missing — expected frequencies will be omitted")

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    summary = {}

    for name, c in CASES.items():
        d = OUT / name
        d.mkdir()
        syms = tuple(np.load(c["ep"], allow_pickle=True)["syms"].tolist())
        ts = np.load(c["ts"], allow_pickle=True)
        x_ts = np.asarray(ts["x"], float).reshape(-1)
        e_ts = float(ts["e"])

        write_xyz(d / "ts.xyz", syms, x_ts, f"{c['label']} — transition state (our certified geometry)")
        gjf(d / "01_ts_freq.gjf", f"{name} TS — frequency check on the supplied geometry",
            f"{ROUTE} Freq", syms, x_ts)
        gjf(d / "02_ts_opt_freq.gjf", f"{name} TS — re-optimise as a saddle, then frequencies",
            f"{ROUTE} Opt=(TS,CalcFC,NoEigenTest,MaxCycles=100) Freq", syms, x_ts)
        gjf(d / "03_ts_irc.gjf", f"{name} TS — IRC both directions",
            f"{ROUTE} IRC=(CalcFC,Both,MaxPoints=40,StepSize=10)", syms, x_ts)

        basin = np.load(c["basin"], allow_pickle=True)
        x_b = np.asarray(basin["x"], float).reshape(-1)
        e_b = float(basin["e"])
        write_xyz(d / "reactant_complex.xyz", syms, x_b,
                  f"{c['label']} — deepest certified reactant basin (n_negative = 0)")
        gjf(d / "04_reactant_complex_opt_freq.gjf", f"{name} reactant complex — optimise + frequencies",
            f"{ROUTE} Opt Freq", syms, x_b)

        e_mono = 0.0
        for i, (mname, mf) in enumerate(c["monomers"], start=5):
            m = np.load(mf, allow_pickle=True)
            msyms = tuple(str(s) for s in m["syms"]) if "syms" in m.files else None
            if msyms is None:
                raise SystemExit(f"{mf} has no symbols; cannot export")
            x_m = np.asarray(m["x"], float).reshape(-1)
            e_mono += float(m["e"])
            write_xyz(d / f"monomer_{mname}.xyz", msyms, x_m,
                      f"{mname} — lowest certified conformer (n_negative = 0)")
            gjf(d / f"{i:02d}_monomer_{mname}_opt_freq.gjf",
                f"{name} monomer {mname} — optimise + frequencies",
                f"{ROUTE} Opt Freq", msyms, x_m)

        rec = dict(
            label=c["label"], n_atoms=len(syms),
            our_energy_hartree=e_ts,
            barrier_vs_complex_eV=round((e_ts - e_b) * EV, 3),
            barrier_vs_separated_eV=round((e_ts - e_mono) * EV, 3),
            expected_n_imaginary=1,
        )
        if name in freqs:
            rec["expected_imaginary_cm"] = round(freqs[name]["imaginary_cm"], 1)
            rec["expected_lowest_real_cm"] = freqs[name]["lowest_real_cm"]
            rec["our_n_negative"] = freqs[name]["n_negative"]
        summary[name] = rec
        print(f"{name}: wrote {len(list(d.iterdir()))} files")

    (OUT / "expected_values.json").write_text(json.dumps(summary, indent=1))
    print(f"\nwrote {OUT}")
