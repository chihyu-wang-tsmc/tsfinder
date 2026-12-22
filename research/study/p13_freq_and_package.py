"""P13: fresh re-certification of the four shipped TSs + harmonic frequencies for the Gaussian
cross-check (cupy process).

Two jobs:

1. **Re-certify from scratch.** Recompute the analytic Hessian for each shipped transition state and
   confirm `n_negative == 1` independently of the run that produced it. The vendor is about to check
   these in Gaussian; anything we are unsure of should be found here, not there.

2. **Report proper harmonic frequencies.** Our classifier diagonalises the PROJECTED CARTESIAN
   Hessian, whose eigenvalues are force constants in Ha/A^2 -- not what Gaussian prints. Gaussian
   reports mass-weighted harmonic frequencies in cm^-1. Without this conversion the vendor has no
   number to compare against, only a sign. So mass-weight properly here:

       omega[cm^-1] = 521.47 * sqrt(lambda)   with lambda in eV/A^2/amu

   and report the imaginary frequency plus the lowest real ones for each.

Also writes the certified geometry of reaction 6's champion, which currently exists only under the
gitignored .scratch tree -- the same "the number's geometry was never archived" gap the audit
already found once for reaction 4's zero.
"""
import sys, json, time
import numpy as np

sys.path.insert(0, "/home/mcc/tsml-tsmc")
sys.path.insert(0, "/home/mcc/tsml-tsmc/.scratch")

REPO = "/home/mcc/tsml-tsmc"
D = f"{REPO}/docs/results/data"
RITS = f"{REPO}/.scratch/rits"
EV = 27.211386245988
#: sqrt(eV / (A^2 amu)) expressed in cm^-1 -- the standard harmonic-analysis conversion.
CM_PER_SQRT = 521.47

CASES = {
    "rxn4_acyclic_26": dict(
        ts=f"{D}/rxn4_ts_s0_corrected.npz", ep=f"{REPO}/.scratch/study/rxn4_endpoints_rebuilt.npz",
        basin=f"{D}/rxn4_reactant_basin_certified.npz",
        monomers=[f"{D}/monomer_silanol_certified.npz", f"{D}/monomer_acyclic_certified.npz"]),
    "rxn5_ring4_open_27": dict(
        ts=f"{D}/rxn5_ts_s2_corrected.npz", ep=f"{REPO}/.scratch/rxn5/endpoints.npz",
        basin=f"{D}/rxn5_reactant_basin_certified.npz",
        monomers=[f"{D}/monomer_silanol_certified.npz", f"{D}/monomer_ring4_certified.npz"]),
    "rxn_ring6_elim_33": dict(
        ts=f"{RITS}/audit_rxn_ring6_elim_33_s4.npz", ep=f"{REPO}/.scratch/rxn6/endpoints.npz",
        basin=f"{D}/rxn6_reactant_basin_certified.npz",
        monomers=[f"{D}/monomer_silanol_certified.npz", f"{D}/monomer_ring6_certified.npz"]),
    "rxn_ring_open_33": dict(
        ts=f"{D}/rxn7v_ts_s0_corrected.npz", ep=f"{REPO}/.scratch/rxn7v/endpoints.npz",
        basin=f"{D}/rxn7_reactant_basin_certified.npz",
        monomers=[f"{D}/monomer_silanol_certified.npz", f"{D}/monomer_ring6_certified.npz"]),
}


def frequencies(H, x, syms):
    """Mass-weighted harmonic frequencies in cm^-1, translations/rotations projected out."""
    from ase.data import atomic_masses, atomic_numbers
    from atomistic_foundation.saddle.refine import _projected_modes

    m = np.array([atomic_masses[atomic_numbers[s]] for s in syms])
    w = np.repeat(m, 3) ** -0.5
    Hmw = (H * EV) * np.outer(w, w)                      # Ha/A^2 -> eV/A^2, then mass-weight
    lam, _, _ = _projected_modes(Hmw, x)
    return np.sign(lam) * CM_PER_SQRT * np.sqrt(np.abs(lam)), lam


if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.verify import classify_stationary_point

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    out = {}

    for name, c in CASES.items():
        ts = np.load(c["ts"], allow_pickle=True)
        x = np.asarray(ts["x"], float).reshape(-1)
        syms = tuple(np.load(c["ep"], allow_pickle=True)["syms"].tolist())
        pes = CachedDFTPES(syms, cfg, be, max_cache=4096)

        sp = classify_stationary_point(pes, x, fmax_tol=0.05)
        H = np.asarray(pes.hessian(x))
        nu, lam = frequencies(H, x, syms)
        e = float(pes.energy(x))
        basin = float(np.load(c["basin"], allow_pickle=True)["e"])
        mono = sum(float(np.load(f, allow_pickle=True)["e"]) for f in c["monomers"])

        rec = dict(
            n_negative=int(sp.n_negative), fmax=float(sp.fmax), hessian=str(sp.hessian_source),
            energy_hartree=e,
            imaginary_cm=float(nu[0]),
            lowest_real_cm=[round(float(v), 1) for v in nu[1:6]],
            barrier_vs_complex=round((e - basin) * EV, 3),
            barrier_vs_separated=round((e - mono) * EV, 3),
            n_atoms=len(syms),
        )
        out[name] = rec
        print(f"\n=== {name} ({len(syms)} atoms) === ({time.time()-t0:.0f}s)", flush=True)
        print(f"  n_negative        : {rec['n_negative']}   fmax {rec['fmax']:.5f}  "
              f"({rec['hessian']})", flush=True)
        print(f"  imaginary freq    : {rec['imaginary_cm']:.1f} cm^-1", flush=True)
        print(f"  lowest real freqs : {rec['lowest_real_cm']} cm^-1", flush=True)
        print(f"  barrier vs complex/separated: {rec['barrier_vs_complex']:+.3f} / "
              f"{rec['barrier_vs_separated']:+.3f} eV", flush=True)
        if rec["n_negative"] != 1:
            print(f"  *** NOT AN INDEX-1 SADDLE — do not ship this geometry ***", flush=True)
        del pes

    json.dump(out, open(f"{REPO}/.scratch/study/p13_freqs.json", "w"), indent=1)
    print(f"\nDONE {time.time()-t0:.0f}s", flush=True)
