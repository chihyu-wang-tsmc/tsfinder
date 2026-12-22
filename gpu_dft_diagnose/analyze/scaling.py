from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ScalingFit:
    exponent: float
    intercept: float
    r2: float


def fit_scaling(sizes, times) -> ScalingFit:
    pairs = [(s, t) for s, t in zip(sizes, times) if s > 0 and t > 0]
    if len(pairs) < 2:
        raise ValueError("need >= 2 positive (size, time) points")
    xs = np.log(np.array([p[0] for p in pairs], dtype=float))
    ys = np.log(np.array([p[1] for p in pairs], dtype=float))
    slope, intercept = np.polyfit(xs, ys, 1)
    pred = slope * xs + intercept
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return ScalingFit(exponent=float(slope), intercept=float(intercept), r2=r2)
