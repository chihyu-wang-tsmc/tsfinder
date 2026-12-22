"""P2: anisotropic TS-region sampling + B3LYP labels (the study's new-data arm).

At each TRAINING reaction's audited TS (rxns 4/5/6; rxn 7 untouched), recompute the analytic
Hessian, then draw displacements in PROJECTED NORMAL-MODE coordinates with per-mode amplitude
sigma_i = A / sqrt(max(|lambda_i|, floor)) -- soft/reaction modes get large amplitudes, stiff bond
stretches get small ones, so the samples trace the valley/ridge structure of exactly the region
every probed model got wrong. Isotropic Cartesian sampling (gate0) produced 25/1010 nuclear-overlap
artifacts (min pair 0.35-0.50 A); mode-space sampling with a min-pair >= 0.7 A reject filter cannot.

Also labels a thinned selection of the mined geometry-only path points (bands strided by 2) for path
coverage. Everything labelled at B3LYP-D3(BJ)/def2-TZVP E+grad. Checkpointed per point.
"""
import os, sys, json, time
import numpy as np

REPO = "/home/mcc/tsml-tsmc"
OUT = f"{REPO}/.scratch/study"
CK = f"{OUT}/p2_labels.npz"
N_TS_SAMPLES = 40
MINPAIR = 0.7
TARGET_RMS = 0.15        # A, typical per-sample displacement RMS
LAM_FLOOR, SIG_CAP = 5e-3, 0.35

TS_FILES = {
    "rxn4": f"{REPO}/docs/results/data/rxn4_ts_s0_corrected.npz",
    "rxn5": f"{REPO}/docs/results/data/rxn5_ts_s2_corrected.npz",
    "rxn6": f"{REPO}/.scratch/rits/audit_rxn_ring6_elim_33_s4.npz",
}
SYMS_SRC = {
    "rxn4": f"{REPO}/docs/results/data/rxn4_ts_rotor.npz",
    "rxn5": f"{REPO}/.scratch/rxn5/endpoints.npz",
    "rxn6": f"{REPO}/.scratch/rxn6/endpoints.npz",
}


def minpair(x):
    p = x.reshape(-1, 3)
    D = np.linalg.norm(p[:, None] - p[None, :], axis=-1)
    np.fill_diagonal(D, 9e9)
    return float(D.min())


if __name__ == "__main__":
    t0 = time.time()
    from ts_finder.method.config import MethodConfig
    from ts_finder.method.backends import get_backend
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from atomistic_foundation.saddle.refine import _projected_modes

    cfg = MethodConfig(functional="b3lyp", basis="def2-tzvp", df=True, disp="d3bj")
    be = get_backend("gpu")
    st = dict(np.load(CK, allow_pickle=True)) if os.path.exists(CK) else {}
    rng = np.random.default_rng(20260804)
    records = json.loads(str(st["meta"])) if "meta" in st else []
    have = {(r["rxn"], r["tag"]) for r in records}

    def label(pes, rxn, tag, x):
        if (rxn, tag) in have:
            return
        e = float(pes.energy(x))
        g = np.asarray(pes.gradient(x), float)
        i = len(records)
        st[f"x_{i}"], st[f"e_{i}"], st[f"g_{i}"] = x, e, g
        records.append(dict(rxn=rxn, tag=tag, i=i))
        st["meta"] = np.array(json.dumps(records))
        np.savez(CK, **st)
        have.add((rxn, tag))
        if len(records) % 10 == 0:
            print(f"  {len(records)} labelled ({time.time()-t0:.0f}s)", flush=True)

    # ---- arm 1: anisotropic TS-region samples ----
    for rxn in ("rxn4", "rxn5", "rxn6"):
        syms = tuple(np.load(SYMS_SRC[rxn], allow_pickle=True)["syms"].tolist())
        x_ts = np.asarray(np.load(TS_FILES[rxn], allow_pickle=True)["x"], float).reshape(-1)
        pes = CachedDFTPES(syms, cfg, be, max_cache=16384)
        hk = f"H_{rxn}"
        if hk in st:
            lam, V, Q = st[f"lam_{rxn}"], st[f"V_{rxn}"], st[f"Q_{rxn}"]
            print(f"[{rxn}] Hessian checkpoint", flush=True)
        else:
            print(f"[{rxn}] analytic Hessian at the audited TS ({len(syms)} atoms)...", flush=True)
            H = np.asarray(pes.hessian(x_ts))
            lam, V, Q = _projected_modes(H, x_ts)
            st[hk], st[f"lam_{rxn}"], st[f"V_{rxn}"], st[f"Q_{rxn}"] = H, lam, V, Q
            st["meta"] = np.array(json.dumps(records))
            np.savez(CK, **st)
            print(f"[{rxn}] modes: n_neg={(lam < -1e-4).sum()}, softest {np.round(lam[:3], 5)} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        sig = 1.0 / np.sqrt(np.maximum(np.abs(lam), LAM_FLOOR))
        # scale so a typical sample has TARGET_RMS Cartesian displacement, then cap per-mode
        A = TARGET_RMS * np.sqrt(len(x_ts)) / np.sqrt(float((sig ** 2).sum()))
        sig = np.minimum(A * sig, SIG_CAP)
        made = rejected = 0
        k = 0
        while made < N_TS_SAMPLES and rejected < 400:
            c = rng.normal(0.0, sig)
            dx = Q @ (V @ c)
            x = x_ts + dx
            k += 1
            if minpair(x) < MINPAIR:
                rejected += 1
                continue
            label(pes, rxn, f"tsdisp_{k}", x)
            made += 1
        print(f"[{rxn}] TS-region: {made} samples, {rejected} rejected by min-pair "
              f"({time.time()-t0:.0f}s)", flush=True)
        del pes

    # ---- arm 2: path coverage from mined geometry-only candidates (bands strided) ----
    mined = np.load(f"{OUT}/mined.npz", allow_pickle=True)
    cand = json.loads(str(mined["cand_meta"]))
    # Amendment (2026-08-04, reported): exclude bands from the FAILED linkage attempts
    # (rxn6_permband/rxn6_band/rxn6_link2 -- documented failures whose geometries are drifting
    # fragments off any physical path). Measured cost of labelling them: ~99 s/point vs 13-19 s for
    # physical points, ~2.3 GPU-h of junk; and AIMNet2 is likely far-OOD there, so their residuals
    # would destabilise training exactly like the nuclear-overlap artifacts did.
    JUNK = ("rxn6_permband", "rxn6_band.npz", "rxn6_link2")
    cand_idx = [i for i, m in enumerate(cand) if not any(j in m["source"] for j in JUNK)]
    print(f"[path] excluded {len(cand)-len(cand_idx)} failed-method band points "
          f"({len(cand_idx)} remain)", flush=True)
    picks = []
    band_ct = {}
    for i in cand_idx:
        m = cand[i]
        if m["note"] == "band":
            src = (m["source"], m["key"].split("[")[0])
            band_ct[src] = band_ct.get(src, 0) + 1
            if band_ct[src] % 2 == 1:                     # stride 2 against correlation
                picks.append(i)
        else:
            picks.append(i)
    print(f"\n[path] {len(picks)} of {len(cand)} candidates selected (bands strided by 2)", flush=True)
    by_rxn = {}
    for i in picks:
        by_rxn.setdefault(cand[i]["rxn"], []).append(i)
    for rxn, idxs in by_rxn.items():
        if rxn not in ("rxn4", "rxn5", "rxn6"):
            continue
        syms = tuple(np.load(SYMS_SRC[rxn], allow_pickle=True)["syms"].tolist())
        pes = CachedDFTPES(syms, cfg, be, max_cache=16384)
        for i in idxs:
            x = np.asarray(mined[f"cand_{i}_x"], float)
            if minpair(x) < MINPAIR:
                continue
            label(pes, rxn, f"path_{i}", x)
        print(f"[path {rxn}] done ({time.time()-t0:.0f}s)", flush=True)
        del pes

    print(f"\nP2 DONE: {len(records)} new labels total, {time.time()-t0:.0f}s", flush=True)
