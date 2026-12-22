"""Session-wide test setup.

Import-order guard: torch (cu128, pulled in by the atomistic_foundation ML
stack) and gpu4pyscf ship conflicting cusolver shared libraries. If torch is
imported first in a process, its cusolver shadows cupy's and a later
``import gpu4pyscf`` dies with ``undefined symbol: cusolverDnDsygvd_bufferSize``.
Because the atomistic_foundation tests (which import torch/e3nn) collect before
the ts_finder GPU tests, the full suite would fail collection on a GPU machine.

Importing gpu4pyscf first binds the correct cusolver symbols; torch then
coexists in the same process. On CPU-only environments gpu4pyscf is not
installed, so this is a harmless no-op and the GPU tests importorskip past.
"""
try:
    import gpu4pyscf  # noqa: F401  -- imported first purely for its cusolver load-order side effect
except ImportError:
    pass
