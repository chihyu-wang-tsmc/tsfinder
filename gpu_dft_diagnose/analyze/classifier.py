from __future__ import annotations
from dataclasses import dataclass
from .amdahl import amdahl_ceiling

_STAGES = ("jk", "diag", "xc", "df", "other")
# Library coverage: stages a mature library already handles well.
_WELL_COVERED = {"jk", "diag"}          # avoid custom kernels
_PARTIAL = {"xc"}                        # possible but usually low ceiling
_XC_CEILING_SIGNIFICANT = 1.5            # below this, the xc kernel ceiling reads as "low"
# Below this serial-hours threshold, dispatching across multiple GPUs isn't worth the setup cost.
_MULTI_GPU_MIN_SERIAL_HOURS = 1.0


@dataclass(frozen=True)
class Diagnosis:
    disease: str
    dominant_stage: str
    dominant_fraction: float
    ceiling: float
    recommendation: str
    kernel_verdict: str


def stage_fractions(row: dict) -> dict[str, float]:
    total = float(row["total_wall"])
    if total <= 0:
        return {s: 0.0 for s in _STAGES}
    return {s: max(0.0, float(row[s])) / total for s in _STAGES}


def kernel_worthiness(stage: str, p: float) -> str:
    ceiling = amdahl_ceiling(p)
    if stage in _WELL_COVERED:
        return (f"{stage}: p={p:.2f}, Amdahl ceiling {ceiling:.2f}x. A mature library "
                f"already covers this — a custom kernel is NOT worth it.")
    if stage in _PARTIAL:
        if ceiling < _XC_CEILING_SIGNIFICANT:
            return (f"{stage}: p={p:.2f}, Amdahl ceiling {ceiling:.2f}x. Grid XC eval is only "
                    f"partially library-covered; a kernel is possible but the ceiling is low — "
                    f"likely not worth it.")
        return (f"{stage}: p={p:.2f}, Amdahl ceiling {ceiling:.2f}x. The ceiling is "
                f"significant ({ceiling:.2f}x), but grid-XC eval is only partially "
                f"library-covered, so a kernel is possible — weigh it against implementation "
                f"cost.")
    return (f"{stage}: p={p:.2f}, Amdahl ceiling {ceiling:.2f}x. Remainder stage; investigate "
            f"what it contains before targeting it.")


def classify(overall_exponent: float, fractions: dict, thresholds: dict) -> Diagnosis:
    dominant = max(fractions, key=fractions.get)
    p = fractions[dominant]
    ceiling = amdahl_ceiling(p)
    verdict = kernel_worthiness(dominant, p)
    b_exp = thresholds.get("b_exponent", 2.7)
    if overall_exponent >= b_exp:
        rec = (f"Disease B (N^{overall_exponent:.2f} blow-up): lower the SCALING — "
               f"linear-scaling DFT; sparse kernels only if the system is gapped.")
        return Diagnosis("B", dominant, p, ceiling, rec, verdict)
    # Disease A: single-point slow, modest exponent, dominant stage library-covered.
    rec = (f"Disease A (single-point slow, exponent {overall_exponent:.2f}): use a CHEAPER "
           f"method / RI / COSX. Dominant stage '{dominant}' has Amdahl ceiling {ceiling:.2f}x "
           f"— custom kernels are Amdahl-limited here.")
    return Diagnosis("A", dominant, p, ceiling, rec, verdict)


def estimate_throughput(single_point_seconds: float, target_count: int,
                        n_gpus: int = 1) -> dict:
    serial_hours = single_point_seconds * target_count / 3600.0
    wall_hours = serial_hours / max(1, n_gpus)
    return {
        "serial_hours": serial_hours,
        "wall_hours_n_gpus": wall_hours,
        "n_gpus": n_gpus,
        "recommend_multi_gpu": serial_hours > _MULTI_GPU_MIN_SERIAL_HOURS and n_gpus > 1,
        "note": ("Disease C (too many calculations): throughput via multi-GPU "
                 "embarrassingly-parallel dispatch; custom kernels do not help."),
    }
