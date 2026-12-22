# gpu_dft_diagnose/cli.py
from __future__ import annotations
import argparse, datetime as _dt
from pathlib import Path
from .runner.config import load_config, expand_matrix
from .runner.backends import get_backend
from .runner.driver import run_single_point
from .systems.ladders import LADDERS
from .report.csv import write_csv, read_rows
from .report.markdown import build_report, write_markdown
from .report.plots import plot_scaling, plot_stack


def _timestamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _cmd_run(args) -> int:
    cfg = load_config(args.config)
    backend = get_backend(cfg.engine)
    ts = _timestamp()
    records = []
    for job in expand_matrix(cfg):
        system = LADDERS[job["ladder"]](job["size"])
        rec = run_single_point(system, job["functional"], job["basis"],
                               job["df_on"], backend, ts)
        records.append(rec)
        print(f"ran {rec.label} {rec.functional}/{rec.basis} df={rec.df_on} "
              f"N_bf={rec.n_bf} total={rec.total_wall:.3g}s")
    out = Path(args.out)
    write_csv(records, out / "results.csv")
    print(f"wrote {out / 'results.csv'} ({len(records)} rows)")
    return 0


def _cmd_report(args) -> int:
    rows = read_rows(args.csv)
    thresholds = {"b_exponent": args.b_exponent}
    md = build_report(rows, thresholds, target_count=args.target_count,
                      n_gpus=args.n_gpus)
    out = Path(args.out)
    write_markdown(md, out / "results.md")
    plot_scaling(rows, out / "plots")
    plot_stack(rows, out / "plots")
    print(f"wrote {out / 'results.md'}")
    return 0


def _cmd_analyze(args) -> int:
    rows = read_rows(args.csv)
    md = build_report(rows, {"b_exponent": args.b_exponent})
    headline = md.split("## Scaling")[0]
    print(headline.strip())
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="gpu-dft-diagnose")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run"); pr.add_argument("--config", required=True)
    pr.add_argument("--out", default="out"); pr.set_defaults(fn=_cmd_run)

    pp = sub.add_parser("report"); pp.add_argument("--csv", required=True)
    pp.add_argument("--out", default="out")
    pp.add_argument("--target-count", type=int, default=None)
    pp.add_argument("--n-gpus", type=int, default=1)
    pp.add_argument("--b-exponent", type=float, default=2.7)
    pp.set_defaults(fn=_cmd_report)

    pa = sub.add_parser("analyze"); pa.add_argument("--csv", required=True)
    pa.add_argument("--b-exponent", type=float, default=2.7)
    pa.set_defaults(fn=_cmd_analyze)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
