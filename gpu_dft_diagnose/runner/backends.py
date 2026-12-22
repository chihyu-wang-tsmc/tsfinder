# gpu_dft_diagnose/runner/backends.py
from __future__ import annotations
import io, resource
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ScfRun:
    energy: float
    scf_iters: int
    n_bf: int
    log_text: str
    peak_mem_mb: float


class Backend(ABC):
    name: str

    @abstractmethod
    def build_mol(self, system, basis): ...

    @abstractmethod
    def run_scf(self, mol, functional: str, df_on: bool, verbose: int = 5) -> ScfRun: ...

    @abstractmethod
    def versions(self) -> dict: ...

    @abstractmethod
    def gpu_model(self) -> str: ...


class CPUBackend(Backend):
    name = "cpu"

    def build_mol(self, system, basis):
        from pyscf import gto
        return gto.M(atom=system.pyscf_atom(), basis=basis, verbose=0)

    def run_scf(self, mol, functional, df_on, verbose=5):
        from pyscf import dft
        buf = io.StringIO()
        mf = dft.RKS(mol)
        mf.xc = functional
        if df_on:
            mf = mf.density_fit()
        mf.verbose = verbose
        mf.stdout = buf                      # capture logger.timer lines
        energy = mf.kernel()
        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return ScfRun(
            energy=float(energy),
            scf_iters=int(getattr(mf, "cycles", getattr(mf, "niter", 1)) or 1),
            n_bf=int(mol.nao_nr()),
            log_text=buf.getvalue(),
            peak_mem_mb=peak_kb / 1024.0,
        )

    def versions(self) -> dict:
        import pyscf
        return {"engine": "cpu", "engine_version": f"pyscf-{pyscf.__version__}",
                "pyscf_version": pyscf.__version__}

    def gpu_model(self) -> str:
        return "none"


def get_backend(name: str) -> Backend:
    if name == "cpu":
        return CPUBackend()
    if name == "gpu":
        from .backends_gpu import GPUBackend      # lazy: only import when asked
        return GPUBackend()
    raise ValueError(f"unknown backend: {name}")
