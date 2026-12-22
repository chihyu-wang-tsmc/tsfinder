# gpu_dft_diagnose/runner/backends_gpu.py
from __future__ import annotations
import io, subprocess
from .backends import Backend, ScfRun


class GPUBackend(Backend):
    name = "gpu"

    def build_mol(self, system, basis):
        from pyscf import gto
        return gto.M(atom=system.pyscf_atom(), basis=basis, verbose=0)

    def run_scf(self, mol, functional, df_on, verbose=5):
        from gpu4pyscf import dft
        import cupy
        buf = io.StringIO()
        mf = dft.RKS(mol)
        mf.xc = functional
        if df_on:
            mf = mf.density_fit()
        mf.verbose = verbose
        mf.stdout = buf
        energy = mf.kernel()
        mempool = cupy.get_default_memory_pool()
        peak_mb = mempool.total_bytes() / (1024.0 ** 2)
        return ScfRun(
            energy=float(energy),
            scf_iters=int(getattr(mf, "cycles", getattr(mf, "niter", 1)) or 1),
            n_bf=int(mol.nao_nr()),
            log_text=buf.getvalue(),
            peak_mem_mb=peak_mb,
        )

    def versions(self) -> dict:
        import pyscf, gpu4pyscf
        return {"engine": "gpu",
                "engine_version": f"gpu4pyscf-{gpu4pyscf.__version__}",
                "pyscf_version": pyscf.__version__}

    def gpu_model(self) -> str:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True)
            return out.strip().splitlines()[0]
        except Exception:
            return "unknown-gpu"
