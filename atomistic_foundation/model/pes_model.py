"""L1: equivariant PES model — minimal e3nn backbone with L2/L3 node features.

Path taken: minimal e3nn-based equivariant model (NOT a mace.modules.MACE wrapper).

Why: mace 0.3.16's `modules.MACE` forward hard-codes its atomic embedding as a
`node_attrs` one-hot-over-`atomic_numbers` tensor consumed by
`LinearNodeEmbeddingBlock`, and its `AtomicData`/forward signature additionally
requires `edge_index`, `shifts`, `unit_shifts`, `cell`, per-batch `head`,
`*_weight` fields, etc. (see `inspect.signature(modules.MACE.__init__)` /
`data.AtomicData.__init__`, probed against the installed package). Wiring
continuous L2 (4-dim) + L3 (3-dim) descriptors into that pipeline as replacement
"node_attrs" is *possible* (the embedding is just a Linear over node_attrs, so a
non-one-hot real vector would flow through), but correctly supplying a full,
consistent set of MACE-required fields (avg_num_neighbors, atomic_energies,
r_max, PBC/shift bookkeeping, etc.) for a task that explicitly wants a TINY,
fast, CPU model is disproportionate risk for M0. The brief authorizes a minimal
e3nn model with the same interface for exactly this situation. mace remains the
M2 production backbone; this module proves the L2/L3-as-invariant-node-scalar
contract end-to-end with real (non-stubbed) equivariant tensor-product message
passing and real autograd forces.

Architecture (deliberately tiny, 2 interaction layers):
  - Per-atom invariant input scalars = concat(L2 element_descriptor(4), L3 features(3)) -> 7-dim.
  - Linear embed -> hidden invariant scalars ("8x0e").
  - Layer 1: e3nn tensor product of node scalars with edge spherical harmonics
    (l=0,1 of the (equivariant, translation-invariant-by-construction) edge
    vector), weights produced by a radial MLP over an invariant distance basis
    (shared_weights=False -- the standard e3nn "convolution" pattern), gated
    nonlinearity -> mixed scalar+vector hidden state ("4x0e+4x1o").
  - Layer 2: same tensor-product convolution, output irreps restricted to pure
    scalars ("8x0e") -- e3nn only keeps CG paths that are consistent with the
    output irreps, so any residual angular (l=1) information the atoms may
    "see" folds back into invariant scalars.
  - Per-atom energy MLP on final invariant scalars, summed over atoms -> scalar E.

Because every intermediate quantity is either a genuine SO(3) tensor built from
(equivariant) edge vectors via `o3.spherical_harmonics`, or an invariant scalar
built from distances / previous invariant scalars, and only the final pure-0e
per-atom output is read out and summed, the total energy is invariant under
global rotation, translation, and atom permutation by construction. Forces are
obtained via `torch.autograd.grad` of that invariant scalar w.r.t. positions,
so they transform correctly (equivariantly) under rotation automatically --
no separate equivariance proof needed for forces.

Everything runs in float64 (`.double()` + float64 tensors throughout) so the
finite-difference force check is accurate to the required 5e-2 tolerance.
"""
from __future__ import annotations

import copy
import os
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

# e3nn 0.4.4's precomputed Wigner-3j constants are loaded via `torch.load` at
# import time. On torch>=2.6 the new default `weights_only=True` rejects that
# checkpoint. mace-torch works around this by setting this env var before
# importing e3nn (see `mace/__init__.py`); we do the same here since this
# module may be imported without mace ever being imported first.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from e3nn import nn as e3nn_nn  # noqa: E402
from e3nn import o3  # noqa: E402
from e3nn.math import soft_one_hot_linspace  # noqa: E402

from atomistic_foundation.model.element_features import element_descriptor  # noqa: E402
from atomistic_foundation.model.electronic_features import FEATURE_DIM  # noqa: E402

_L2_DIM = 4
_NODE_IN_DIM = _L2_DIM + FEATURE_DIM  # 4 (L2) + 3 (L3) = 7

_R_MAX = 5.0          # Angstrom -- generous cutoff for the small test molecules
_NUM_BASIS = 8         # radial (distance) basis functions


class Batch:
    """Model input for one structure: positions + per-atom invariant scalar features.

    Only `positions` carries geometry; `node_scalars` (L2 descriptor concatenated
    with L3 electronic features) is rotation/translation/permutation-consistent
    per-atom invariant data. A fully-connected (all-pairs) edge list is built
    once at construction time.
    """

    def __init__(self, symbols: Sequence[str], positions: np.ndarray, electronic_feat: np.ndarray):
        self.symbols = list(symbols)
        self.n = len(self.symbols)
        if self.n < 1:
            raise ValueError("Batch requires at least one atom")

        l2 = np.stack([element_descriptor(s) for s in self.symbols]).astype(np.float64)  # (n,4)
        l3 = np.asarray(electronic_feat, dtype=np.float64).reshape(self.n, FEATURE_DIM)  # (n,3)
        self.node_scalars = np.concatenate([l2, l3], axis=1)  # (n,7) invariant per-atom scalars

        self.positions = np.asarray(positions, dtype=np.float64).reshape(self.n, 3)

        src, dst = [], []
        for i in range(self.n):
            for j in range(self.n):
                if i != j:
                    src.append(i)
                    dst.append(j)
        self.edge_src = np.array(src, dtype=np.int64)
        self.edge_dst = np.array(dst, dtype=np.int64)

    def rotate_translate(self, R: np.ndarray, t: np.ndarray) -> "Batch":
        """Return a new Batch with positions rotated by R and translated by t.

        node_scalars (L2/L3, invariant) and connectivity are untouched -- only
        geometry moves, which is exactly the contract the invariance tests probe.
        """
        b = copy.deepcopy(self)
        R = np.asarray(R, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        b.positions = self.positions @ R.T + t
        return b


def build_batch(symbols: Sequence[str], positions: np.ndarray, electronic_feat: np.ndarray) -> Batch:
    """Build model input: attach L2 element_descriptor + L3 features as per-node invariant scalars."""
    return Batch(symbols, positions, electronic_feat)


class _ConvLayer(nn.Module):
    """One e3nn tensor-product message-passing layer (standard e3nn "convolution" pattern).

    message_ij = TensorProduct(node_scalars[j], Y_lm(edge_vec_ij)) with weights
    produced by a radial MLP over an invariant distance basis (shared_weights=False).
    Messages are summed at the destination node, then combined with a self-interaction
    (Linear) skip connection.
    """

    def __init__(self, irreps_in: o3.Irreps, irreps_sh: o3.Irreps, irreps_out: o3.Irreps, num_basis: int):
        super().__init__()
        self.irreps_in = irreps_in
        self.irreps_sh = irreps_sh
        self.irreps_out = irreps_out

        self.tp = o3.FullyConnectedTensorProduct(irreps_in, irreps_sh, irreps_out, shared_weights=False)
        self.radial_mlp = e3nn_nn.FullyConnectedNet([num_basis, 16, self.tp.weight_numel], torch.relu)
        self.skip = o3.Linear(irreps_in, irreps_out)

    def forward(self, node_scalars, edge_src, edge_dst, edge_sh, edge_radial_embed, n_nodes):
        weight = self.radial_mlp(edge_radial_embed)
        edge_msg = self.tp(node_scalars[edge_src], edge_sh, weight)  # (n_edges, irreps_out.dim)
        agg = torch.zeros(n_nodes, self.irreps_out.dim, dtype=edge_msg.dtype, device=edge_msg.device)
        agg = agg.index_add(0, edge_dst, edge_msg)
        return agg + self.skip(node_scalars)


class PESModel(nn.Module):
    """Equivariant PES: scalar energy from invariant node features + geometry, forces via autodiff."""

    def __init__(self, hidden_scalars: int = 4, num_basis: int = _NUM_BASIS, r_max: float = _R_MAX):
        super().__init__()
        self.num_basis = num_basis
        self.r_max = r_max

        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax=1)  # "1x0e+1x1o"

        irreps_embed = o3.Irreps(f"{2 * hidden_scalars}x0e")
        self.embed = nn.Linear(_NODE_IN_DIM, irreps_embed.dim)

        # layer 1: mix in angular info -> scalars + vectors, gated nonlinearity
        irreps_scalars = o3.Irreps(f"{hidden_scalars}x0e")
        irreps_gates = o3.Irreps(f"{hidden_scalars}x0e")
        irreps_gated = o3.Irreps(f"{hidden_scalars}x1o")
        irreps_layer1_out = (irreps_scalars + irreps_gates + irreps_gated).simplify()
        self.layer1 = _ConvLayer(irreps_embed, self.irreps_sh, irreps_layer1_out, num_basis)
        self.gate = e3nn_nn.Gate(
            irreps_scalars, [torch.relu],
            irreps_gates, [torch.sigmoid],
            irreps_gated,
        )
        irreps_mid = self.gate.irreps_out  # "hidden_scalars x0e + hidden_scalars x1o"

        # layer 2: fold any remaining angular info back into pure invariant scalars
        irreps_out2 = o3.Irreps(f"{2 * hidden_scalars}x0e")
        self.layer2 = _ConvLayer(irreps_mid, self.irreps_sh, irreps_out2, num_basis)

        self.readout = nn.Sequential(
            nn.Linear(irreps_out2.dim, irreps_out2.dim),
            nn.ReLU(),
            nn.Linear(irreps_out2.dim, 1),
        )

        self.double()  # float64 throughout for accurate finite-difference forces

    def _forward(self, positions: torch.Tensor, node_scalars: torch.Tensor,
                 edge_src: torch.Tensor, edge_dst: torch.Tensor) -> torch.Tensor:
        n = positions.shape[0]

        h = self.embed(node_scalars)

        if edge_src.numel() > 0:
            edge_vec = positions[edge_dst] - positions[edge_src]
            edge_len = edge_vec.norm(dim=1)
            edge_sh = o3.spherical_harmonics(self.irreps_sh, edge_vec, normalize=True, normalization="component")
            edge_radial_embed = soft_one_hot_linspace(
                edge_len, start=0.0, end=self.r_max, number=self.num_basis, basis="gaussian", cutoff=True
            ).to(h.dtype)

            h = self.layer1(h, edge_src, edge_dst, edge_sh, edge_radial_embed, n)
            h = self.gate(h)
            h = self.layer2(h, edge_src, edge_dst, edge_sh, edge_radial_embed, n)

        per_atom_energy = self.readout(h)  # (n, 1) -- built only from invariant scalars
        return per_atom_energy.sum()

    def energy(self, batch: Batch) -> torch.Tensor:
        positions = torch.tensor(batch.positions, dtype=torch.float64, requires_grad=False)
        node_scalars = torch.tensor(batch.node_scalars, dtype=torch.float64)
        edge_src = torch.tensor(batch.edge_src, dtype=torch.long)
        edge_dst = torch.tensor(batch.edge_dst, dtype=torch.long)
        return self._forward(positions, node_scalars, edge_src, edge_dst)

    def energy_forces(self, batch: Batch):
        positions = torch.tensor(batch.positions, dtype=torch.float64, requires_grad=True)
        node_scalars = torch.tensor(batch.node_scalars, dtype=torch.float64)
        edge_src = torch.tensor(batch.edge_src, dtype=torch.long)
        edge_dst = torch.tensor(batch.edge_dst, dtype=torch.long)
        energy = self._forward(positions, node_scalars, edge_src, edge_dst)
        (grad,) = torch.autograd.grad(energy, positions, create_graph=False)
        forces = -grad
        return energy, forces
