"""Parse PySCF / GPU4PySCF verbose timer lines into StageTimings.

Honest & coarse: unattributable wall-time -> `other`. Never fabricate splits.
Timer line format (PySCF logger.timer): 'CPU time for <label> <c> sec, wall time <w> sec'.

Real-world label shapes differ by engine (captured from actual verbose=5 logs):
  - CPU pyscf: emits 'vxc', 'setting up grids', 'initialize scf', 'cycle'/'cycle=N',
    'SCF' -- there is NO separate vj/vk/eig line at this verbosity, so J/K time is
    NOT separable on CPU and honestly falls into `other`.
  - gpu4pyscf: emits 'veff' (the combined J+K+XC Fock build) and 'vxc' (the XC
    subset, nested inside veff -- one vxc line precedes one veff line per SCF
    cycle). So across a run Sum(veff) >= Sum(vxc), and J(+K) time is
    Sum(veff) - Sum(vxc).

Aggregate/rollup lines (cycle, cycle=N, scf_cycle, SCF, SCF initialization,
initialize scf, setting up grids) are excluded from the leaf-timer sums below --
their wall time is a superset of the leaf timers and would double-count if summed.
"""
from __future__ import annotations
import re
from .records import StageTimings

_LINE = re.compile(
    r"CPU time for\s+(?P<label>.+?)\s+[\d.]+\s*sec,\s*wall time\s+(?P<wall>[\d.]+)\s*sec"
)

_VXC_KEYWORDS = ("vxc", "nr_rks", "nr_uks", "numint")
_VJVK_KEYWORDS = ("vj and vk", "get_jk", " vj ", " vk ")
_DF_KEYWORDS = ("cderi", "int3c", "density fit", " df ")
_DIAG_KEYWORDS = (" eig ", "scf_diis")


def _is_aggregate(low: str) -> bool:
    """True for rollup/timer lines whose wall time is a superset of the leaf
    sub-timers we accumulate below (cycle, SCF, SCF initialization, setting up
    grids, ...). These must be excluded so nothing double-counts."""
    if "cycle" in low:
        return True
    if low == "scf":
        return True
    if "initializ" in low and "scf" in low:
        return True
    if "setting up grids" in low:
        return True
    return False


def _matches_any(padded_label: str, needles: tuple[str, ...]) -> bool:
    return any(needle in padded_label for needle in needles)


def parse_stage_timings(log_text: str, total_wall: float) -> StageTimings:
    vxc_sum = veff_sum = vjvk_sum = df_sum = diag_sum = 0.0

    for m in _LINE.finditer(log_text):
        low = m.group("label").strip().lower()
        wall = float(m.group("wall"))

        if _is_aggregate(low):
            continue

        padded = f" {low} "  # word-boundary padding for short tokens (vj/vk/df)

        if _matches_any(padded, _VXC_KEYWORDS):
            vxc_sum += wall
        elif "veff" in low:
            veff_sum += wall
        elif _matches_any(padded, _VJVK_KEYWORDS):
            vjvk_sum += wall
        elif _matches_any(padded, _DF_KEYWORDS):
            df_sum += wall
        elif _matches_any(padded, _DIAG_KEYWORDS):
            diag_sum += wall
        # else: unattributable leaf line -> its wall time is not in `known`
        # below, so it lands honestly in `other`.

    xc = vxc_sum
    # explicit vj/vk (CPU-style) OR derived J(+K) from veff - vxc (GPU-style)
    jk = vjvk_sum + max(0.0, veff_sum - vxc_sum)
    df = df_sum
    diag = diag_sum
    known = xc + jk + df + diag

    if known > total_wall and known > 0:
        # nested-timer double-count guard: scale down proportionally
        scale = total_wall / known
        xc, jk, df, diag = xc * scale, jk * scale, df * scale, diag * scale
        other = 0.0
    else:
        other = max(0.0, total_wall - known)

    return StageTimings(jk=jk, diag=diag, xc=xc, df=df, other=other)
