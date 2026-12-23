"""Markdown rendering of a finished run.

Reports state what was certified and, just as importantly, what was not: a barrier from a single
conformer is an upper bound and says so, and a candidate whose connectivity the learned surface
could not resolve is named rather than quietly dropped.
"""
from __future__ import annotations

import json
from pathlib import Path


def _along(directions) -> str:
    """Table cell: does each mode run along the reaction? Records from before the check have none."""
    return ", ".join(f"{'yes' if d['along_reaction'] else 'NO'} ({d['alignment']:.2f})"
                     for d in directions or [] if d) or "—"


def render(rundir) -> str:
    path = Path(rundir)
    if path.is_dir():
        path = path / "result.json"
    if not path.exists():
        raise FileNotFoundError(f"no result.json under {rundir}")
    rec = json.loads(path.read_text())

    # Every field is optional: a record may exist after only the endpoints stage has run, and a
    # report that crashes on a partial run is useless exactly when it is most wanted.
    out = [f"# {rec.get('reaction', '(unknown reaction)')} — transition-state search", ""]
    from tsfind.surfaces import reference_label

    out += [f"**Run started:** {rec.get('started', '—')} · "
            f"**Search surface:** `{rec.get('surface', 'not run')}` · "
            f"**Reference:** `{reference_label()}`", ""]

    result = rec.get("result") or {}
    if result.get("certified"):
        out += ["## Result: CERTIFIED", "",
                f"- `n_negative` = **{result['n_negative']}** "
                f"({result.get('hessian', 'hessian')})",
                f"- reaction mode {result['reaction_mode']:+.4f} Ha/A^2, "
                f"fmax {result['fmax']:.5f}"]
        way = result.get("direction")
        if way:
            out.append(f"- the mode runs {'along' if way['along_reaction'] else '**NOT along**'} "
                       f"the reaction (alignment {way['alignment']:.2f}, "
                       f"{way['reacting_share']:.0%} of its motion on the reacting atoms)")
        if result.get("barrier_eV") is not None:
            out.append(f"- **barrier {result['barrier_eV']:+.3f} eV** vs {result['reference']}")
        if result.get("connects") is not None:
            out.append(f"- IRC {'connects the reaction' if result['connects'] else 'does NOT connect'}")
        out.append(f"- geometry: `{result.get('geometry', '')}`")
    else:
        out += ["## Result: NOT CERTIFIED", "",
                f"- {result.get('reason', 'see the stage table')}"]
    out.append("")

    out += ["## Stages", "", "| stage | status | seconds | detail |", "|---|---|---|---|"]
    for s in rec.get("stages", []):
        detail = ", ".join(f"{k}={v}" for k, v in s.get("detail", {}).items()
                           if k not in ("ranking", "certified"))
        out.append(f"| {s['name']} | {s['status']} | {s['seconds']:.0f} | {detail[:160]} |")
    out.append("")

    for s in rec.get("stages", []):
        ranking = s.get("detail", {}).get("ranking")
        if ranking:
            out += ["## Candidate ranking (search surface — advisory)", "",
                    "| candidate | surface barrier (eV) | connects | dominant mode | "
                    "along the reaction |",
                    "|---|---|---|---|---|"]
            for r in ranking:
                conn = ("unresolved" if r.get("unresolved") else
                        "yes" if r.get("connects") else "no")
                out.append(f"| s{r['index']} | {r['barrier']:+.3f} | {conn} | "
                           f"{r.get('mode', '—')} | {_along([r.get('direction')])} |")
            out += ["", "Ranking is advisory: the surface's own ranking error is comparable to the "
                        "conformer gaps that decide a champion, which is why the reference stage "
                        "certifies every candidate inside that error band.", ""]
        certified = s.get("detail", {}).get("certified")
        if certified:
            out += ["## Reference certification", "",
                    "| candidate | n_negative | along the reaction | barrier (eV) | connects | "
                    "refine steps |",
                    "|---|---|---|---|---|---|"]
            for c in certified:
                out.append(f"| s{c['index']} | {c['n_negative']} | {_along(c.get('directions'))} | "
                           f"{'—' if c['barrier_eV'] is None else format(c['barrier_eV'], '+.3f')} | "
                           f"{c['connects']} | {c['steps']} |")
            out.append("")

    out += ["## How to read this", "",
            "- `n_negative == 1` from a Hessian is what makes a geometry a transition state. "
            "Force convergence alone is not stationarity.",
            "- *Along the reaction* asks whether a negative mode lengthens the breaking bonds while "
            "shortening the forming ones (alignment 0-1, one entry per negative mode). It is a "
            "warning light, not part of the verdict: a **NO** on an index-1 saddle means some other "
            "motion, such as a rotating group, until a DFT IRC says otherwise.",
            "- A barrier from a single conformer is an **upper bound**; this family's "
            "single-conformer barriers ran 0.20-0.47 eV high.",
            "- Barriers against a reactant complex are not unique at the 0.05 eV level (the "
            "complex is a manifold of near-degenerate basins). Prefer separated reactants for "
            "anything shipped.", ""]
    return "\n".join(out)
