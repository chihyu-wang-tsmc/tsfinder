"""Run directories, checkpoints, and the three stages — each runnable as its own process.

**Why three processes and not one function.** torch (the learned surfaces) and cupy (the reference
DFT backend) cannot share a process: importing both yields an undefined `cusolverDnDsygvd_bufferSize`
symbol. They also tend to want different resolved environments. So the pipeline is three commands
that hand a run directory to each other:

    tsfind endpoints <rxn>    reference level   builds and accepts the endpoints
    tsfind search    <rxn>    learned surface   drive + ensemble -> ranked candidates
    tsfind certify   <rxn>    reference level   acceptance, Hessian verdict, IRC, barrier

`tsfind run` simply spawns those three in order, so it works even when the two halves need
different environments (`--nn-cmd` / `--dft-cmd`).

Everything expensive is checkpointed. These runs are hours long, and this project has lost work to
a wiped tmpfs, two OOMs and a stale MPS server; re-running a completed stage costs nothing.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


class Checkpoint:
    """Durable key/value store backed by one npz file.

    `put` flushes immediately: a checkpoint written after the next step begins is a checkpoint that
    does not survive the crash it exists for.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._d: dict = {}
        if self.path.exists():
            self._d = dict(np.load(self.path, allow_pickle=True))

    def get(self, key):
        v = self._d.get(key)
        if v is None:
            return None
        if isinstance(v, np.ndarray) and v.dtype == object and v.shape == ():
            return v.item()
        return v

    def put(self, *kv) -> None:
        if len(kv) % 2:
            raise ValueError("put() takes alternating key, value pairs")
        for k, v in zip(kv[::2], kv[1::2]):
            self._d[k] = v
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, **self._d)

    def __contains__(self, key) -> bool:
        return key in self._d


@dataclass
class StageRecord:
    name: str
    status: str                     # "ok" | "failed" | "skipped"
    seconds: float
    detail: dict = field(default_factory=dict)


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    return str(o)


class RunDir:
    """One reaction's working directory: checkpoints, geometries, log, and a growing record."""

    def __init__(self, root, reaction: str):
        self.root = Path(root) / reaction
        self.root.mkdir(parents=True, exist_ok=True)
        self.reaction = reaction
        self.checkpoint = Checkpoint(self.root / "checkpoint.npz")
        self.log_path = self.root / "run.log"
        self.record_path = self.root / "result.json"
        self.record = self._load_record()

    def _load_record(self) -> dict:
        if self.record_path.exists():
            return json.loads(self.record_path.read_text())
        return dict(reaction=self.reaction, started=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    stages=[], result={})

    def log(self, msg: str = "") -> None:
        print(msg, flush=True)
        with open(self.log_path, "a") as fh:
            fh.write(msg + "\n")

    def save_geometry(self, name: str, syms, x, comment: str = "") -> Path:
        from tsfind.geometry import write_xyz

        path = self.root / f"{name}.xyz"
        write_xyz(path, syms, x, comment)
        return path

    def stage(self, name: str, status: str, seconds: float, **detail) -> None:
        self.record["stages"] = [s for s in self.record["stages"] if s["name"] != name]
        self.record["stages"].append(asdict(StageRecord(name, status, round(seconds, 1), detail)))
        self.flush()

    def stage_status(self, name: str) -> str | None:
        for s in self.record["stages"]:
            if s["name"] == name:
                return s["status"]
        return None

    def flush(self) -> Path:
        self.record_path.write_text(json.dumps(self.record, indent=1, default=_jsonable))
        return self.record_path


def load_samples(rx, explicit=None, log=print):
    """TS candidate geometries for the ensemble stage.

    Explicit file first (a generator such as RitS emits a multi-frame XYZ), then a bundled set for a
    known reaction, then nothing — in which case the caller falls back to the drive seed alone and
    the resulting barrier is a single-conformer UPPER BOUND.
    """
    from tsfind.geometry import read_xyz_frames

    if explicit:
        frames = read_xyz_frames(explicit)
        log(f"  {len(frames)} candidate(s) from {explicit}")
        return frames
    bundled = Path(__file__).resolve().parent.parent / "data" / "ts_samples" / f"{rx.name}.xyz"
    if bundled.exists():
        frames = read_xyz_frames(bundled)
        log(f"  {len(frames)} bundled candidate(s) for {rx.name}")
        return frames
    log("  no TS candidate set supplied — the ensemble stage will fall back to the drive seed, "
        "and any barrier reported is then a SINGLE-CONFORMER UPPER BOUND")
    return []


# ---------------------------------------------------------------------------------------------
# stage 0 — endpoints (reference level)
# ---------------------------------------------------------------------------------------------

def bundled_endpoints(name: str) -> Path | None:
    """Certified endpoints shipped with the package, so a first run need not rebuild them."""
    p = Path(__file__).resolve().parent.parent / "data" / "endpoints" / f"{name}.npz"
    return p if p.exists() else None


def stage_endpoints(reaction: str, *, out: str = "runs", source: str | None = None,
                    build: bool = False) -> int:
    from tsfind import reactions as R
    from tsfind.endpoints import build_endpoints
    from tsfind.surfaces import make_surface

    rx = R.load(reaction)
    rd = RunDir(out, rx.name)
    log = rd.log
    t0 = time.time()

    if source is None and not build:
        found = bundled_endpoints(rx.name)
        if found is not None:
            source = str(found)
            log(f"[endpoints] using the endpoints bundled for {rx.name} "
                f"(pass --build to construct them from SMILES instead)")

    if source:
        d = np.load(source, allow_pickle=True)
        rd.checkpoint.put("endpoint_react", np.asarray(d["x_react"], float).reshape(-1),
                          "endpoint_react_e", float(d["e_react"]) if "e_react" in d.files else np.nan,
                          "endpoint_prod", np.asarray(d["x_prod"], float).reshape(-1),
                          "endpoint_prod_e", float(d["e_prod"]) if "e_prod" in d.files else np.nan)
        log(f"[endpoints] imported from {source}")
        rd.stage("endpoints", "ok", time.time() - t0, source=source)
        return 0

    log(f"[endpoints] {rx.name}: building from mapped SMILES at the reference level")
    eps = build_endpoints(lambda s: make_surface("dft", s), rx, checkpoint=rd.checkpoint, log=log)
    ok = all(e.accepted for e in eps.values())
    rd.save_geometry("endpoint_reactant", rx.symbols, eps["react"].x)
    rd.save_geometry("endpoint_product", rx.symbols, eps["prod"].x)
    rd.stage("endpoints", "ok" if ok else "failed", time.time() - t0,
             binding_eV={k: round(v.binding_eV, 3) for k, v in eps.items()},
             separated_energy={k: v.energy_separated for k, v in eps.items()})
    if not ok:
        log("[endpoints] REJECTED: binding energy outside (-0.6, +0.05) eV. The placement, not the "
            "chemistry, is being measured — check the atom map and the contact pairs.")
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------
# stage 1+2 — drive and ensemble (learned surface)
# ---------------------------------------------------------------------------------------------

def stage_search(reaction: str, *, out: str = "runs", surface: str = "esen",
                 samples: str | None = None, device: str = "cuda", policy: str = "auto",
                 skip_drive: bool = False, skip_ensemble: bool = False) -> int:
    from tsfind import ensemble as E
    from tsfind import reactions as R
    from tsfind.drive import run_drive
    from tsfind.surfaces import INFO, make_surface

    rx = R.load(reaction)
    rd = RunDir(out, rx.name)
    log, ck = rd.log, rd.checkpoint

    x_react = ck.get("endpoint_react")
    x_prod = ck.get("endpoint_prod")
    if x_react is None or x_prod is None:
        log("[search] no endpoints in the run directory — run `tsfind endpoints` first "
            "(or pass --endpoints to import them)")
        return 1

    log(f"[search] {rx.name} on {INFO[surface].label} ({INFO[surface].level})")
    log(f"         this stage costs NO reference calculations and claims nothing")
    pes = make_surface(surface, rx.symbols, device=device)
    rd.record["surface"] = surface

    if not skip_drive:
        t0 = time.time()
        dr = run_drive(pes, rx, x_react, x_prod, policy=policy, checkpoint=ck, log=log)
        rd.save_geometry("drive_seed", rx.symbols, dr.x_seed, f"drive top {dr.top_index}")
        ck.put("drive_seed_geometry", dr.x_seed)
        rd.stage("drive", "ok" if dr.intermediate_ok else "failed", time.time() - t0,
                 barrier_estimate_eV=round(dr.barrier_estimate, 3), top_index=dr.top_index,
                 diagnostic=dr.diagnostic, refine_converged=dr.refine_converged)

    if skip_ensemble:
        return 0

    t0 = time.time()
    frames = load_samples(rx, samples, log=log)
    seed = ck.get("drive_seed_geometry")
    # Generators POOL (STAGES.md rule): the drive seed joins the candidate set rather than being
    # displaced by it. rxn6_cage taught this the hard way -- its drive found a clean asynchronous
    # four-centre top while every RitS sample was junk, and the seed never became a candidate.
    # Appended LAST so cached ensemble indices for earlier candidates stay valid.
    if seed is not None:
        frames = list(frames) + [np.asarray(seed).reshape(-1, 3)]
        log("  + drive seed appended as the last candidate")
    if not frames:
        rd.stage("ensemble", "skipped", time.time() - t0)
        return 1

    cands = E.run_ensemble(pes, rx, frames, x_react, x_prod=x_prod, checkpoint=ck, log=log)
    surv = E.survivors(cands)
    for c in surv:
        rd.save_geometry(f"candidate_s{c.index}", rx.symbols, c.x,
                         f"surface barrier {c.barrier:+.3f} eV")
    ck.put("candidate_order", np.array([c.index for c in surv]))
    rd.stage("ensemble", "ok" if surv else "failed", time.time() - t0,
             n_candidates=len(cands), n_survivors=len(surv), single_conformer=len(frames) == 1,
             ranking=[dict(index=c.index, barrier=round(c.barrier, 3), connects=c.connects,
                           unresolved=c.unresolved,
                           mode=round(c.mode, 4) if np.isfinite(c.mode) else None,
                           direction=c.direction.record() if c.direction else None,
                           note=c.note) for c in cands])
    if not surv:
        log("[search] no candidate survived the connectivity screen — nothing to certify")
        return 1
    log(f"[search] {len(surv)} candidate(s) ready for certification")
    return 0


# ---------------------------------------------------------------------------------------------
# stage 3 — acceptance (reference level)
# ---------------------------------------------------------------------------------------------

def stage_certify(reaction: str, *, out: str = "runs", max_certify: int = 3,
                  error_band: float | None = None, irc_policy: str = "auto") -> int:
    """Accept candidates at the reference level.

    `irc_policy` decides where the expensive connectivity check runs:

    * ``auto`` (default) — only for candidates the learned-surface screen could not resolve. A DFT
      IRC is two free relaxations on a 33-atom system and can take hours; repeating a verdict the
      cheap screen already made with a resolvable mode buys nothing.
    * ``always`` — re-check every certified saddle on DFT.
    * ``never`` — skip it. Then a saddle that connects nothing can survive, because a Hessian
      cannot tell the difference: that failure is real and is why ``auto`` is not ``never``.
    """
    from tsfind import certify as C
    from tsfind import reactions as R
    from tsfind.surfaces import make_surface, scf_solves

    if error_band is None:
        error_band = C.DEFAULT_ERROR_BAND
    rx = R.load(reaction)
    rd = RunDir(out, rx.name)
    log, ck = rd.log, rd.checkpoint

    ranking, single = None, True      # absent ensemble record => treat the result as one conformer
    for s in rd.record["stages"]:
        if s["name"] == "ensemble":
            ranking = s["detail"].get("ranking")
            single = s["detail"].get("single_conformer", False)
    order = ck.get("candidate_order")
    if order is None:
        log("[certify] no candidates in the run directory — run `tsfind search` first")
        return 1
    order = [int(i) for i in np.asarray(order).reshape(-1)]

    by_index = {r["index"]: r for r in (ranking or [])}

    log(f"[certify] {rx.name}: working down the ranked candidates until one certifies as a "
        f"connecting index-1 saddle, then out to {error_band} eV beyond it (cap {max_certify})")

    dft = make_surface("dft", rx.symbols)
    e_react = ck.get("endpoint_react_e")
    t0 = time.time()
    certified = []
    champ_bar = None            # surface barrier of the best candidate certified so far
    for i in order:
        # Stop rules, in order. Note the FIRST one: while nothing has certified yet we keep going,
        # because the surface's leader can be a saddle that certifies index-1 and still connects
        # nothing — reaction 6 offers exactly that at a LOWER barrier than its true transition
        # state. Pre-selecting a fixed slice off the top of the ranking would end the run there and
        # report failure while the right answer sat two rows down.
        if len(certified) >= max_certify:
            log(f"  reached the {max_certify}-geometry cap; stopping")
            break
        bar = by_index.get(i, {}).get("barrier")
        if champ_bar is not None and bar is not None and bar - champ_bar > error_band:
            log(f"  s{i} is {bar - champ_bar:+.3f} eV beyond the certified champion, outside the "
                f"{error_band} eV band — stopping")
            break
        x = ck.get(f"ens_x_{i}")
        if x is None:
            x = ck.get("drive_seed_geometry")
        if x is None:
            log(f"[certify] candidate s{i} has no geometry in the checkpoint — re-run "
                f"`tsfind search` for this reaction")
            return 1
        cert = C.accept(dft, x, rx, tag=str(i), checkpoint=ck, log=log)
        if cert.is_transition_state and irc_policy != "never":
            screened = by_index.get(i, {})
            unresolved = bool(screened.get("unresolved"))
            if irc_policy == "always" or unresolved or not screened:
                if unresolved:
                    log("  the learned surface could not resolve this candidate's connectivity "
                        "(dominant mode below the floor), so it is being decided here")
                log("  IRC on relaxed landings — this is the expensive part; two free relaxations "
                    "at the reference level")
                cert.connects, cert.irc = C.irc(dft, rx, cert.x, checkpoint=ck, tag=str(i), log=log)
            else:
                # The learned-surface screen already decided this one, with a mode stiff enough to
                # be resolvable. Repeating it at reference cost buys nothing and can add hours.
                cert.connects = bool(screened.get("connects"))
                log(f"  connectivity: {cert.connects} (from the learned-surface screen, dominant "
                    f"mode {screened.get('mode')}; pass --irc always to re-check on DFT)")
        if e_react is not None and np.isfinite(e_react):
            cert.barrier_eV = C.barrier_eV(cert.energy, float(e_react))
            cert.reference = "the reactant complex"
        log(f"  s{i}: {cert.summary()}")
        rd.save_geometry(f"certified_s{i}", rx.symbols, cert.x, cert.summary())
        certified.append((i, cert))
        if cert.is_transition_state and cert.connects is not False and champ_bar is None:
            champ_bar = bar if bar is not None else float("-inf")

    good = [(i, c) for i, c in certified if c.is_transition_state and c.connects is not False]
    champion = min(good, key=lambda p: p[1].energy) if good else None
    rd.stage("certify", "ok" if champion else "failed", time.time() - t0,
             scf_solves=scf_solves(dft),
             certified=[dict(index=str(i), n_negative=c.n_negative,
                             barrier_eV=None if c.barrier_eV is None else round(c.barrier_eV, 3),
                             connects=c.connects, steps=c.refine_steps,
                             directions=[d.record() for d in c.directions])
                        for i, c in certified])

    if champion:
        i, c = champion
        rd.record["result"] = dict(
            certified=True, candidate=f"s{i}", n_negative=c.n_negative,
            reaction_mode=round(float(c.vib[0]), 4), direction=c.directions[0].record(),
            fmax=round(c.fmax, 5),
            barrier_eV=None if c.barrier_eV is None else round(c.barrier_eV, 3),
            reference=c.reference, connects=c.connects, hessian=c.hessian_source,
            geometry=f"certified_s{i}.xyz",
            single_conformer_upper_bound=bool(single))
        rd.flush()
        log(f"\n=== CERTIFIED: {c.summary()} ===")
        if single:
            log("NOTE: one conformer only, so this barrier is an UPPER BOUND. Supply a candidate "
                "set with --samples for an ensemble result; single-conformer barriers in this "
                "family ran 0.20-0.47 eV high.")
        return 0

    rd.record["result"] = dict(certified=False,
                               reason="no candidate certified as a connecting index-1 saddle")
    rd.flush()
    log("\n=== NOT CERTIFIED — see result.json ===")
    return 1


# ---------------------------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------------------------

def run_all(reaction: str, *, out: str = "runs", surface: str = "esen", samples: str | None = None,
            endpoints: str | None = None, device: str = "cuda", policy: str = "auto",
            max_certify: int = 3, nn_cmd: str | None = None, dft_cmd: str | None = None) -> int:
    """Spawn the three stages as separate processes, in order.

    Separate processes because torch and cupy cannot coexist in one, and because the two halves may
    need different environments — override with `--nn-cmd` / `--dft-cmd`.
    """
    base = [sys.executable, "-m", "tsfind.cli"]
    nn = nn_cmd.split() if nn_cmd else base
    dft = dft_cmd.split() if dft_cmd else base

    steps = [
        (dft, ["endpoints", reaction, "--out", out] + (["--source", endpoints] if endpoints else [])),
        (nn, ["search", reaction, "--out", out, "--surface", surface, "--device", device,
              "--policy", policy] + (["--samples", samples] if samples else [])),
        (dft, ["certify", reaction, "--out", out, "--max-certify", str(max_certify)]),
    ]
    for cmd, argv in steps:
        printable = " ".join(cmd + argv)
        print(f"\n$ {printable}\n", flush=True)
        rc = subprocess.run(cmd + argv).returncode
        if rc != 0:
            print(f"\nstage failed (exit {rc}): {printable}")
            print("checkpoints are on disk — fix the cause and re-run this stage alone to resume")
            return rc
    return 0
