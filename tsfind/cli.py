"""Command-line interface.

    tsfind doctor                 what is installed, what is missing, what that blocks
    tsfind list                   bundled reactions and available surfaces
    tsfind inspect   <reaction>   bonds, drive coordinate, cost estimate — no calculation
    tsfind verify    <file.xyz>   is this geometry a transition state? (standalone, reference level)

    tsfind endpoints <reaction>   reference level: build and accept the endpoints
    tsfind search    <reaction>   learned surface: drive + ensemble, zero reference cost
    tsfind certify   <reaction>   reference level: acceptance, Hessian verdict, IRC, barrier
    tsfind run       <reaction>   all three of the above, as separate processes

    tsfind report    <rundir>     markdown summary of a finished run

`verify` is deliberately usable on its own: point it at any geometry from any source and it answers
the only question that matters — how many negative Hessian eigenvalues, from an analytic Hessian.

The three pipeline stages are separate commands because torch and cupy cannot share a process, and
because the learned-surface half and the reference half often need different environments.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Matplotlib is pulled in transitively and warns loudly when it cannot write its cache. That noise
# lands on a first-time user before any of our output does, so give it somewhere to write.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "mpl-cache"))

from tsfind import __version__  # noqa: E402

# Rough per-geometry reference cost, measured on 26-33 atom systems on one RTX PRO 6000.
SECONDS_PER_GRADIENT = {26: 15, 33: 27}
SECONDS_PER_ANALYTIC_HESSIAN = {26: 194, 33: 350}


def _cost_hint(n_atoms: int) -> tuple[int, int]:
    grad = SECONDS_PER_GRADIENT.get(min(SECONDS_PER_GRADIENT, key=lambda k: abs(k - n_atoms)), 20)
    hess = SECONDS_PER_ANALYTIC_HESSIAN.get(
        min(SECONDS_PER_ANALYTIC_HESSIAN, key=lambda k: abs(k - n_atoms)), 300)
    return grad, hess


def cmd_list(args) -> int:
    from tsfind import reactions as R
    from tsfind.surfaces import INFO, SURFACES

    names = R.available()
    print(f"bundled reactions ({R.level_of_theory()}):")
    if not names:
        print("  (none — pass a mapped reaction SMILES directly)")
    for n in names:
        try:
            rx = R.load(n)
            print(f"  {n:<22s} {rx.n_atoms:>3d} atoms  break {list(rx.breaking)}  "
                  f"form {list(rx.forming)}")
        except Exception as exc:                      # a bad entry must not hide the good ones
            print(f"  {n:<22s} unavailable: {exc}")
    print("\nsurfaces:")
    for key in SURFACES:
        info = INFO[key]
        mark = "  [reference]" if info.is_reference else ""
        print(f"  {key:<8s} {info.label:<34s} {info.level}{mark}")
        print(f"           {info.notes}")
    return 0


def cmd_doctor(args) -> int:
    """Report what works before a vendor spends an afternoon finding out the hard way."""
    import importlib

    print(f"tsfind {__version__}")
    print(f"python {sys.version.split()[0]}\n")

    checks = [
        ("numpy", "core", None),
        ("scipy", "core", None),
        ("rdkit", "endpoint construction from SMILES", "--extra embed"),
        ("pyscf", "reference DFT (CPU)", None),
        ("gpu4pyscf", "reference DFT (GPU)", "--extra gpu"),
        ("cupy", "reference DFT (GPU)", "--extra gpu"),
        ("torch", "learned surfaces", None),
        ("fairchem.core", "OMol25 surfaces (esen, uma)", "--with fairchem-core"),
        ("aimnet2calc", "AIMNet2 surface", "--with aimnet2calc"),
        ("tblite", "GFN2-xTB surface", "--with tblite"),
    ]
    missing = []
    for mod, why, how in checks:
        try:
            importlib.import_module(mod)
            print(f"  ok      {mod:<16s} {why}")
        except Exception as exc:
            # Always show WHY. A missing package and a broken one need different fixes, and a
            # doctor that prints only "MISSING" sends people to reinstall something they have.
            reason = f"{type(exc).__name__}: {str(exc).splitlines()[0][:90]}"
            print(f"  MISSING {mod:<16s} {why}")
            print(f"          {reason}"
                  + (f"\n          → try: uv run {how}" if how else ""))
            missing.append(mod)

    print()
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info()
            print(f"  GPU     {name}, {free / 2**30:.1f} of {total / 2**30:.1f} GiB free")
        else:
            print("  GPU     not visible to torch — learned surfaces will run on CPU (slow)")
    except Exception:
        print("  GPU     unknown (torch not importable)")

    print("\n  OMol25 model access (gated on HuggingFace):")
    try:
        from fairchem.core import pretrained_mlip
        for model in ("esen-sm-conserving-all-omol", "uma-s-1p1"):
            try:
                pretrained_mlip.get_predict_unit(model, device="cpu")
                print(f"    ok      {model}")
            except Exception as exc:
                kind = type(exc).__name__
                hint = ("accept the licence at huggingface.co/facebook/OMol25 (and /UMA) "
                        "then run: hf auth login")
                print(f"    BLOCKED {model}  ({kind}) → {hint}")
    except Exception:
        print("    skipped (fairchem-core not installed)")

    print("\n  known environment traps:")
    print("    * torch and cupy must not share a process (undefined cusolver symbol) — tsfind")
    print("      already runs learned surfaces and DFT in separate stages, so this only bites")
    print("      custom scripts.")
    print("    * a stale CUDA MPS server makes cupy report cudaErrorDevicesUnavailable;")
    print("      clear it with:  echo quit | nvidia-cuda-mps-control")

    blocking = [m for m in missing if m in ("numpy", "scipy")]
    return 1 if blocking else 0


def cmd_inspect(args) -> int:
    from tsfind import reactions as R

    rx = R.load(args.reaction)
    grad, hess = _cost_hint(rx.n_atoms)
    print(f"{rx.name}: {rx.n_atoms} atoms, elements {sorted(set(rx.symbols))}")
    print(f"  breaking bonds : {list(rx.breaking)}")
    print(f"  forming bonds  : {list(rx.forming)}")
    print(f"  substrate ring : {rx.has_ring}   (changing bond in a ring: {rx.ring_changing})")
    print(f"  drive coordinate ({args.policy}): {list(rx.drive_pairs(args.policy))}")
    if rx.metadata.get("mechanism"):
        print(f"  vendor note    : {rx.metadata['mechanism']}")
    print("\nreference-level cost at this size (measured):")
    print(f"  one gradient          ~{grad} s")
    print(f"  one analytic Hessian  ~{hess} s")
    print(f"  acceptance of one geometry (2 steps + 1 Hessian) ~{2 * grad + hess} s")
    print("\nlearned-surface stages are seconds to minutes and cost no DFT.")
    return 0


def cmd_verify(args) -> int:
    """Standalone certification: point this at any geometry and get the Hessian verdict."""
    import numpy as np

    from tsfind import certify as C
    from tsfind import reactions as R
    from tsfind.geometry import read_xyz
    from tsfind.surfaces import INFO, make_surface

    syms, x = read_xyz(args.geometry)
    print(f"{args.geometry}: {len(syms)} atoms, elements {sorted(set(syms))}")
    rx = R.load(args.reaction) if args.reaction else None
    if rx and syms != rx.symbols:
        raise ValueError(f"the atoms of {args.geometry} are not in the map order of {rx.name}, so "
                         f"there is no telling which of its bonds should break and form")
    if args.surface != "dft":
        print(f"WARNING: --surface {args.surface} is NOT a certification. Learned surfaces cannot\n"
              f"         count Hessian eigenvalues: measured 4-12 negative modes at geometries a\n"
              f"         DFT Hessian calls index 1. Use this only as a cheap pre-screen.")
    pes = make_surface(args.surface, syms)
    print(f"surface: {INFO[args.surface].label}")

    if args.refine:
        print(f"refining to fmax {args.fmax} first…")
        cert = C.accept(pes, x, rx, fmax=args.fmax, tag="verify")
    else:
        cert = C.classify(pes, x, rx)

    print()
    print(f"  n_negative      : {cert.n_negative}")
    print(f"  fmax            : {cert.fmax:.5f}")
    print(f"  lowest modes    : {np.round(cert.vib[:4], 5)}")
    print(f"  Hessian source  : {cert.hessian_source}")
    verdict = ("TRANSITION STATE" if cert.is_transition_state else
               "MINIMUM" if cert.is_minimum else f"index-{cert.n_negative} saddle — NOT a species")
    way = ", ".join(f"{d.eigenvalue:+.4f} {'along' if d.along_reaction else 'NOT along'} the "
                    f"reaction ({d.alignment:.2f})" for d in cert.directions)
    if cert.n_negative:
        print(f"  mode direction  : {way or 'not checked — pass --reaction to say which bonds move'}")
    print(f"  verdict         : {verdict}")
    if not cert.is_transition_state and not cert.is_minimum:
        print("\n  An index > 1 point is neither a species nor a transition state. If it came from\n"
              "  a force-converged optimisation, note that force convergence is not stationarity:\n"
              "  four of four intermediates in one delivered report failed exactly this check.")
    if args.out:
        Path(args.out).write_text(
            "\n".join([f"geometry {args.geometry}", f"n_negative {cert.n_negative}",
                       f"fmax {cert.fmax:.6f}", f"modes {list(np.round(cert.vib[:6], 6))}",
                       f"hessian {cert.hessian_source}"]
                      + ([f"mode direction {way}"] if way else [])
                      + [f"verdict {verdict}"]) + "\n")
        print(f"\nwrote {args.out}")
    return 0 if (cert.is_transition_state or cert.is_minimum) else 2


def cmd_endpoints(args) -> int:
    from tsfind.run import stage_endpoints

    return stage_endpoints(args.reaction, out=args.out, source=args.source, build=args.build)


def cmd_search(args) -> int:
    from tsfind.run import stage_search

    return stage_search(args.reaction, out=args.out, surface=args.surface, samples=args.samples,
                        device=args.device, policy=args.policy, skip_drive=args.no_drive,
                        skip_ensemble=args.no_ensemble)


def cmd_certify(args) -> int:
    from tsfind.run import stage_certify

    return stage_certify(args.reaction, out=args.out, max_certify=args.max_certify,
                         error_band=args.error_band, irc_policy=args.irc_policy)


def cmd_run(args) -> int:
    from tsfind.run import run_all

    return run_all(args.reaction, out=args.out, surface=args.surface, samples=args.samples,
                   endpoints=args.endpoints, device=args.device, policy=args.policy,
                   max_certify=args.max_certify, nn_cmd=args.nn_cmd, dft_cmd=args.dft_cmd)


def cmd_report(args) -> int:
    from tsfind.report import render

    text = render(args.rundir)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tsfind",
        description="Certified transition-state search. A learned surface explores; a DFT Hessian "
                    "decides.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="start with:  tsfind doctor   then:  tsfind list")
    p.add_argument("--version", action="version", version=f"tsfind {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="bundled reactions and surfaces").set_defaults(func=cmd_list)
    sub.add_parser("doctor", help="check the environment").set_defaults(func=cmd_doctor)

    q = sub.add_parser("inspect", help="show derived bonds and cost estimate, run nothing")
    q.add_argument("reaction")
    q.add_argument("--policy", default="auto", choices=["auto", "forming", "all"])
    q.set_defaults(func=cmd_inspect)

    v = sub.add_parser("verify", help="certify one geometry (works standalone)")
    v.add_argument("geometry", help="single-frame .xyz")
    v.add_argument("--reaction", help="bundled name or mapped SMILES: also report whether each "
                                      "negative mode moves the bonds this reaction breaks and forms")
    v.add_argument("--surface", default="dft", help="default dft; anything else is a pre-screen")
    v.add_argument("--refine", action="store_true", help="refine to a stationary point first")
    v.add_argument("--fmax", type=float, default=0.005)
    v.add_argument("--out", help="write a plain-text certificate here")
    v.set_defaults(func=cmd_verify)

    e = sub.add_parser("endpoints", help="build and accept the endpoints (reference level)")
    e.add_argument("reaction")
    e.add_argument("--out", default="runs")
    e.add_argument("--source", help="npz with x_react/x_prod to import instead of building")
    e.add_argument("--build", action="store_true",
                   help="construct from SMILES even when bundled endpoints exist")
    e.set_defaults(func=cmd_endpoints)

    s = sub.add_parser("search", help="drive + ensemble on the learned surface (no DFT)")
    s.add_argument("reaction")
    s.add_argument("--out", default="runs")
    s.add_argument("--surface", default="esen")
    s.add_argument("--samples", help="multi-frame .xyz of TS candidates (e.g. from RitS)")
    s.add_argument("--device", default="cuda")
    s.add_argument("--policy", default="auto", choices=["auto", "forming", "all"])
    s.add_argument("--no-drive", action="store_true")
    s.add_argument("--no-ensemble", action="store_true")
    s.set_defaults(func=cmd_search)

    c = sub.add_parser("certify", help="reference-level acceptance of the search's candidates")
    c.add_argument("reaction")
    c.add_argument("--out", default="runs")
    c.add_argument("--max-certify", type=int, default=3)
    c.add_argument("--error-band", type=float, default=None,
                   help="certify every candidate within this many eV of the leader "
                        "(default 0.08, sized to the surface's measured ranking error)")
    c.add_argument("--irc", dest="irc_policy", default="auto",
                   choices=["auto", "always", "never"],
                   help="where to run the DFT connectivity check: auto (only where the learned "
                        "surface could not resolve it), always, or never")
    c.set_defaults(func=cmd_certify)

    r = sub.add_parser("run", help="endpoints + search + certify, as three separate processes")
    r.add_argument("reaction")
    r.add_argument("--out", default="runs")
    r.add_argument("--surface", default="esen")
    r.add_argument("--samples")
    r.add_argument("--endpoints", help="npz to import instead of building endpoints")
    r.add_argument("--device", default="cuda")
    r.add_argument("--policy", default="auto", choices=["auto", "forming", "all"])
    r.add_argument("--max-certify", type=int, default=3)
    r.add_argument("--nn-cmd", help="command prefix for the learned-surface stage, if it needs a "
                                    "different environment (default: this interpreter)")
    r.add_argument("--dft-cmd", help="command prefix for the reference stages")
    r.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="markdown summary of a run directory")
    rep.add_argument("rundir")
    rep.add_argument("--out")
    rep.set_defaults(func=cmd_report)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted — checkpoints are on disk; re-run the same command to resume")
        return 130
    except (ImportError, KeyError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
