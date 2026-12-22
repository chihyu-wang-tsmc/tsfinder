from __future__ import annotations
import math
from typing import Sequence


def amdahl_ceiling(p: float) -> float:
    p = max(0.0, min(float(p), 1.0))
    return math.inf if p >= 1.0 else 1.0 / (1.0 - p)


def joint_ceiling(ps: Sequence[float]) -> float:
    total = sum(max(0.0, float(p)) for p in ps)
    return math.inf if total >= 1.0 else 1.0 / (1.0 - total)
