# gpu_dft_diagnose/runner/driver.py
from __future__ import annotations
import time
from .records import RunRecord
from .timing import parse_stage_timings


def run_single_point(system, functional, basis, df_on, backend, timestamp) -> RunRecord:
    mol = backend.build_mol(system, basis)
    t0 = time.perf_counter()
    scf = backend.run_scf(mol, functional, df_on, verbose=5)
    total_wall = time.perf_counter() - t0
    timings = parse_stage_timings(scf.log_text, total_wall)
    vers = backend.versions()
    return RunRecord(
        label=system.label, formula=system.formula, size=system.size,
        n_atom=system.n_atom, n_bf=scf.n_bf, functional=functional, basis=basis,
        df_on=df_on, total_wall=total_wall, timings=timings, scf_iters=scf.scf_iters,
        energy=scf.energy, peak_mem_mb=scf.peak_mem_mb, engine=backend.name,
        engine_version=vers["engine_version"], pyscf_version=vers["pyscf_version"],
        gpu_model=backend.gpu_model(), timestamp=timestamp,
    )
