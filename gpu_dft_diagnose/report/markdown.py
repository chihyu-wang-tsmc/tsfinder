from __future__ import annotations
from gpu_dft_diagnose.analyze.scaling import fit_scaling, ScalingFit
from gpu_dft_diagnose.analyze.classifier import (
    stage_fractions, classify, estimate_throughput,
)
from gpu_dft_diagnose.analyze.amdahl import amdahl_ceiling, joint_ceiling

_STAGES = ("jk", "diag", "xc", "df", "other")
_INSUFFICIENT_DATA = "insufficient data (need ≥2 sizes)"


def _safe_fit(sizes, times) -> ScalingFit | None:
    """Wrap fit_scaling so a single-point (or all-non-positive) group degrades
    to None instead of raising ValueError."""
    try:
        return fit_scaling(sizes, times)
    except ValueError:
        return None


def _ladder_of(row):
    return row["label"].split("_")[0]


def _group_key(row):
    return (row["functional"], _ladder_of(row), row["basis"],
            str(row.get("df_on", "False")))


def _by_group(rows):
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(_group_key(r), []).append(r)
    for k in groups:
        groups[k].sort(key=lambda r: float(r["n_bf"]))
    return dict(sorted(groups.items()))


def build_report(rows, thresholds, target_count=None, n_gpus=1) -> str:
    lines: list[str] = ["# gpu-dft-diagnose report", ""]

    if not rows:
        lines.append("No runs to report.")
        return "\n".join(lines)

    groups = _by_group(rows)

    # Headline diagnosis: prefer a group with >=2 points (a real fit), taking
    # the one whose max N_bf is largest (ties broken by the sorted key for
    # determinism). If every group is a singleton, fall back to the group
    # containing the single largest-N_bf row overall and let _safe_fit
    # degrade gracefully.
    overall_sorted = sorted(rows, key=lambda r: float(r["n_bf"]))
    overall_biggest = overall_sorted[-1]
    multi = {k: g for k, g in groups.items() if len(g) >= 2}
    if multi:
        headline_key = max(multi, key=lambda k: (float(multi[k][-1]["n_bf"]), k))
    else:
        headline_key = _group_key(overall_biggest)
    headline_group = groups[headline_key]
    fn_big, ladder_big, basis_big, df_big = headline_key

    fit_big = _safe_fit([float(r["n_bf"]) for r in headline_group],
                        [float(r["total_wall"]) for r in headline_group])
    group_biggest = headline_group[-1]
    fr_big = stage_fractions(group_biggest)
    headline_exponent = fit_big.exponent if fit_big is not None else 0.0
    diag = classify(headline_exponent, fr_big, thresholds)
    exponent_text = (f"**{fit_big.exponent:.2f}** (R²={fit_big.r2:.3f})"
                      if fit_big is not None else f"**{_INSUFFICIENT_DATA}**")
    headline_label = f"{fn_big} / {ladder_big} / {basis_big} / df={df_big}"
    lines += [
        "## Diagnosis",
        "",
        f"- **Disease {diag.disease}** — {diag.recommendation}",
        f"- Fitted total-time exponent (`{headline_label}`): {exponent_text}",
        f"- Dominant stage: **{diag.dominant_stage}** "
        f"(fraction {diag.dominant_fraction:.2f}), Amdahl ceiling "
        f"**{diag.ceiling:.2f}×**",
        f"- Kernel verdict: {diag.kernel_verdict}",
        "",
    ]

    # Per-group scaling tables + exponents: one clean (functional, ladder,
    # basis, df) monotone ladder in N_bf per section.
    for (fn, ladder, basis, df_on), grp in groups.items():
        section_label = f"{fn} / {ladder} / {basis} / df={df_on}"
        lines += [f"## Scaling — {section_label}", "",
                  "| N_bf | total | jk | diag | xc | df | other | SCF it |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in grp:
            lines.append(
                f"| {r['n_bf']} | {float(r['total_wall']):.3g} | "
                f"{float(r['jk']):.3g} | {float(r['diag']):.3g} | "
                f"{float(r['xc']):.3g} | {float(r['df']):.3g} | "
                f"{float(r['other']):.3g} | {r['scf_iters']} |")
        fit = _safe_fit([float(r["n_bf"]) for r in grp],
                        [float(r["total_wall"]) for r in grp])
        if fit is not None:
            lines += ["", f"Fitted exponent: **{fit.exponent:.2f}** "
                          f"(R²={fit.r2:.3f})", ""]
        else:
            lines += ["", f"Fitted exponent: **{_INSUFFICIENT_DATA}**", ""]

        # Stage fraction + Amdahl at the largest size for this group.
        big = grp[-1]
        fr = stage_fractions(big)
        lines += [f"### Stage fractions & Amdahl ceilings — {section_label} "
                  f"(N_bf={big['n_bf']})", "",
                  "| stage | fraction p | Amdahl ceiling 1/(1−p) |",
                  "|---|---|---|"]
        for s in _STAGES:
            lines.append(f"| {s} | {fr[s]:.3f} | {amdahl_ceiling(fr[s]):.2f}× |")
        lines.append("")

        # Joint Amdahl ceiling of the top-2 stages by fraction (spec §6: "top-2
        # stages jointly"). Stable tie-break by stage name for determinism.
        top2 = sorted(_STAGES, key=lambda s: (-fr[s], s))[:2]
        s1, s2 = top2
        lines.append(
            f"Joint ceiling (top-2: {s1}+{s2}) = {joint_ceiling([fr[s1], fr[s2]]):.2f}×")
        lines.append("")

    # GPU-vs-CPU speedup if both engines are present.
    engines = {r.get("engine") for r in rows}
    if {"cpu", "gpu"} <= engines:
        lines += _speedup_section(rows)

    # Optional Disease-C hint.
    if target_count:
        est = estimate_throughput(float(overall_biggest["total_wall"]), target_count, n_gpus)
        lines += ["## Disease-C hint (throughput)", "",
                  f"- target_count = {target_count}, single-point ≈ "
                  f"{float(overall_biggest['total_wall']):.3g}s",
                  f"- serial ≈ {est['serial_hours']:.1f} h; on {n_gpus} GPUs ≈ "
                  f"{est['wall_hours_n_gpus']:.1f} h",
                  f"- {est['note']}", ""]

    return "\n".join(lines)


def _speedup_section(rows) -> list[str]:
    out = ["## GPU-vs-CPU speedup", "",
           "| label | functional | basis | CPU s | GPU s | speedup |",
           "|---|---|---|---|---|---|"]
    def key(r):
        return (r["label"], r["functional"], r["basis"])
    cpu = {key(r): float(r["total_wall"]) for r in rows if r.get("engine") == "cpu"}
    gpu = {key(r): float(r["total_wall"]) for r in rows if r.get("engine") == "gpu"}
    for k in sorted(set(cpu) & set(gpu)):
        sp = cpu[k] / gpu[k] if gpu[k] > 0 else float("inf")
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | {cpu[k]:.3g} | "
                   f"{gpu[k]:.3g} | {sp:.1f}× |")
    out.append("")
    return out


def write_markdown(text: str, path) -> None:
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
