from __future__ import annotations
from pathlib import Path

_STAGES = ("jk", "diag", "xc", "df", "other")


def _mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        return None


def plot_scaling(rows, out_dir):
    plt = _mpl()
    if plt is None:
        return None
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: float(r["n_bf"]))
    nbf = [float(r["n_bf"]) for r in rows]
    fig, ax = plt.subplots()
    ax.loglog(nbf, [float(r["total_wall"]) for r in rows], "o-", label="total")
    for s in _STAGES:
        ax.loglog(nbf, [max(1e-12, float(r[s])) for r in rows], ".--", label=s)
    ax.set_xlabel("N_bf"); ax.set_ylabel("wall time (s)")
    ax.legend(); ax.set_title("DFT scaling")
    path = out / "scaling.png"
    fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)
    return str(path)


def plot_stack(rows, out_dir):
    plt = _mpl()
    if plt is None:
        return None
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: float(r["n_bf"]))
    sizes = [float(r["n_bf"]) for r in rows]
    totals = [max(1e-12, float(r["total_wall"])) for r in rows]
    fracs = {s: [float(r[s]) / t for r, t in zip(rows, totals)] for s in _STAGES}
    fig, ax = plt.subplots()
    bottom = [0.0] * len(rows)
    for s in _STAGES:
        ax.bar(range(len(rows)), fracs[s], bottom=bottom, label=s)
        bottom = [b + f for b, f in zip(bottom, fracs[s])]
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([str(int(n)) for n in sizes])
    ax.set_xlabel("N_bf"); ax.set_ylabel("stage fraction")
    ax.legend(); ax.set_title("stage fraction vs size")
    path = out / "stack.png"
    fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)
    return str(path)
