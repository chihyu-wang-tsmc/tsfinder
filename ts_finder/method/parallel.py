"""Concurrent evaluation of independent nuclear gradients on one GPU.

WHY: the finite-difference Hessian is 2*3n INDEPENDENT gradient solves (156 at 26 atoms, ~41 min
sequentially) and is the dominant cost of certification. Those solves have no data dependence, so
they can run concurrently.

GROUNDED (2026-07-21, 26-atom b3lyp-d3/def2-tzvp/DF, RTX PRO 6000):

    workers   without MPS          with CUDA MPS
      1       15.7 s/gradient      15.8 s/gradient
      2       14.5 s  (1.08x)       9.6 s  (1.65x)
      4       13.8 s  (1.14x)       7.1 s  (2.23x)
      8       out of memory        out of memory

**CUDA MPS is what makes this worth doing.** Without it, kernels from different processes are
time-sliced rather than run concurrently, so the 1.1x is nothing. The GPU is NOT compute-saturated
by one solve — a 560-basis-function SCF iteration takes 0.77 s where the FLOP count implies well
under a millisecond, i.e. the kernels are small and latency-bound and leave the SMs mostly idle.
MPS lets a second process fill them. Start the daemon before using this:

    export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log
    nvidia-cuda-mps-control -d

Without the daemon this still works and still returns correct numbers — just barely faster than
sequential. Worker count above 4 exhausts GPU memory (each process holds its own gpu4pyscf pool),
so `workers` is capped conservatively.
"""
from __future__ import annotations
import multiprocessing as mp
import numpy as np

_ANGSTROM_PER_BOHR = 0.52917721

MAX_WORKERS = 4          # measured OOM at 8; 4 delivers 2.2x and leaves headroom


def _worker(payload):
    """One gradient in a fresh process. CUDA requires 'spawn', so everything is rebuilt here from
    picklable data rather than inherited. Optional dm0 warm-starts the SCF (M24)."""
    symbols, cfg, backend_name, charge, mult, x, dm0 = payload
    from .backends import get_backend
    from ..io.species import Species
    from .gradient import energy_and_gradient
    pos = np.asarray(x, dtype=float).reshape(len(symbols), 3)
    species = Species(charge, tuple((s, float(p[0]), float(p[1]), float(p[2]))
                                    for s, p in zip(symbols, pos)), mult)
    _, g = energy_and_gradient(species, cfg, get_backend(backend_name), dm0=dm0)
    return (np.asarray(g) / _ANGSTROM_PER_BOHR).reshape(-1)      # flat Ha/Angstrom, as DFTPES does


def _worker_dm(payload):
    """Cold solve that ALSO returns the density matrix, to warm its neighbours."""
    symbols, cfg, backend_name, charge, mult, x = payload
    from .backends import get_backend
    from ..io.species import Species
    from .gradient import energy_and_gradient
    pos = np.asarray(x, dtype=float).reshape(len(symbols), 3)
    species = Species(charge, tuple((s, float(p[0]), float(p[1]), float(p[2]))
                                    for s, p in zip(symbols, pos)), mult)
    _, g, dm = energy_and_gradient(species, cfg, get_backend(backend_name), return_dm=True)
    return (np.asarray(g) / _ANGSTROM_PER_BOHR).reshape(-1), np.asarray(dm)


def make_gradient_map(symbols, cfg, backend_name: str = "gpu", *, workers: int = MAX_WORKERS,
                      charge: int = 0, mult: int = 1, warm_start: bool = False):
    """Return `gradient_map(geometries) -> list[flat gradient]` for `_fd_hessian(gradient_map=...)`.

    `warm_start` MEASURED AND REJECTED for certification use (2026-07-29): cold-vs-cold Hessian
    eigenvalues repeat to 4.6e-7, but warm-vs-cold deviates by 8.6e-4 — sitting AT the 1e-3
    neg_tol scale that mode counting decides on, i.e. warm-starting can flip soft-mode verdicts.
    Wall gain measured only 1.12x (not the profiled ~1.5x hope; gradient+overhead dominate the
    solve). Default stays False; do NOT enable for certification Hessians.

    Each geometry is a flat (3n,) Angstrom vector; gradients come back in the SAME ORDER, which the
    Hessian assembly depends on. Units and sign match `DFTPES.gradient` exactly, so the resulting
    Hessian is the one the sequential path would have produced.

    A worker that raises propagates — a silently-dropped gradient would corrupt one Hessian row and
    could flip a mode count, which is the one thing certification must never do.

    CALLER REQUIREMENT: CUDA forces the 'spawn' start method, so every worker re-imports the calling
    module. Any script that uses this MUST guard its body:

        if __name__ == "__main__":
            ...

    Without the guard the workers re-run the script top level, try to spawn their own workers, and
    Python aborts with "An attempt has been made to start a new process before the current process
    has finished its bootstrapping phase."
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1; got {workers}")
    workers = min(workers, MAX_WORKERS)
    symbols = tuple(symbols)

    def gradient_map(geometries):
        dm = None
        geometries = [np.asarray(g, dtype=float) for g in geometries]
        if warm_start and len(geometries) > 1:
            # One cold solve on the first geometry yields the density that warms every other
            # displacement in this batch (FD displacements share one electronic state; M24
            # measured 11 -> ~4 SCF iterations). Falls back per-worker if a warm solve fails.
            ctx0 = mp.get_context("spawn")
            with ctx0.Pool(processes=1) as pool:
                g0, dm = pool.apply(_worker_dm,
                                    ((symbols, cfg, backend_name, charge, mult, geometries[0]),))
            rest = geometries[1:]
            payloads = [(symbols, cfg, backend_name, charge, mult, g, dm) for g in rest]
            out_first = [np.asarray(g0)]
        else:
            payloads = [(symbols, cfg, backend_name, charge, mult, g, None) for g in geometries]
            out_first = []
        # Halve the worker count and retry on out-of-memory. Each process holds its own gpu4pyscf
        # memory pool, so the safe worker count depends on system size AND on whatever else is using
        # the GPU right now -- which a caller cannot reliably predict. Twice this cost hours of
        # checkpointed work: a 33-atom refinement and a concurrent drive OOM'd because the worker
        # count was copied from a smaller, uncontended run. Degrading to sequential is always
        # correct; the numbers do not depend on the schedule.
        n = workers
        while True:
            try:
                if n == 1:
                    return out_first + [_worker(p) for p in payloads]
                ctx = mp.get_context("spawn")
                with ctx.Pool(processes=n) as pool:
                    return out_first + pool.map(_worker, payloads)
            except Exception as exc:
                if "out of memory" not in str(exc).lower() or n == 1:
                    raise
                n = max(1, n // 2)
                print(f"[parallel] GPU out of memory at {min(n * 2, workers)} workers; "
                      f"retrying with {n}", flush=True)

    return gradient_map
