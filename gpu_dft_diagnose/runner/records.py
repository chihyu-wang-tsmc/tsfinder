# gpu_dft_diagnose/runner/records.py
from __future__ import annotations
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class StageTimings:
    jk: float
    diag: float
    xc: float
    df: float
    other: float

    @property
    def total(self) -> float:
        return self.jk + self.diag + self.xc + self.df + self.other

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class RunRecord:
    label: str
    formula: str
    size: int
    n_atom: int
    n_bf: int
    functional: str
    basis: str
    df_on: bool
    total_wall: float
    timings: StageTimings
    scf_iters: int
    energy: float
    peak_mem_mb: float
    engine: str
    engine_version: str
    pyscf_version: str
    gpu_model: str
    timestamp: str

    FIELDS = [
        "label", "formula", "size", "n_atom", "n_bf", "functional", "basis",
        "df_on", "total_wall", "jk", "diag", "xc", "df", "other", "scf_iters",
        "energy", "peak_mem_mb", "engine", "engine_version", "pyscf_version",
        "gpu_model", "timestamp",
    ]

    def to_row(self) -> dict[str, str]:
        base = {
            "label": self.label, "formula": self.formula, "size": self.size,
            "n_atom": self.n_atom, "n_bf": self.n_bf, "functional": self.functional,
            "basis": self.basis, "df_on": self.df_on, "total_wall": self.total_wall,
            "scf_iters": self.scf_iters, "energy": self.energy,
            "peak_mem_mb": self.peak_mem_mb, "engine": self.engine,
            "engine_version": self.engine_version, "pyscf_version": self.pyscf_version,
            "gpu_model": self.gpu_model, "timestamp": self.timestamp,
        }
        base.update(self.timings.as_dict())
        return {k: str(base[k]) for k in self.FIELDS}
