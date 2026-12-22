"""Energy+force training loop for the equivariant PES model.

Force-matching needs forces that are differentiable w.r.t. model parameters, so the training
forward computes them with `create_graph=True` (double-backward through the e3nn tensor products)
— unlike the inference `PESModel.energy_forces`, which uses `create_graph=False`.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class TrainExample:
    batch: object          # pes_model.Batch
    energy: float          # target energy (Hartree)
    forces: np.ndarray     # target forces (n,3), Ha/Angstrom


def _energy_forces_train(model, batch):
    """Forward with create_graph=True so the force is differentiable w.r.t. parameters."""
    pos = torch.tensor(batch.positions, dtype=torch.float64, requires_grad=True)
    ns = torch.tensor(batch.node_scalars, dtype=torch.float64)
    es = torch.tensor(batch.edge_src, dtype=torch.long)
    ed = torch.tensor(batch.edge_dst, dtype=torch.long)
    energy = model._forward(pos, ns, es, ed)
    (grad,) = torch.autograd.grad(energy, pos, create_graph=True)
    return energy, -grad


def train(model, examples, *, epochs: int, lr: float = 1e-2,
          w_energy: float = 1.0, w_force: float = 1.0, seed: int = 0,
          batch_size: int | None = None) -> list:
    """Train on energy+force targets. Returns per-epoch summed loss.

    `batch_size=None` (default) is full batch: ONE optimizer step per epoch, so `epochs` is also the
    step count — cheap only for tiny example counts. Setting `batch_size` takes an Adam step per
    mini-batch (examples reshuffled each epoch), giving ceil(len/batch_size) steps per epoch at the
    same cost per epoch — the optimizer, not the forward pass, is usually what starves this model.
    """
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(examples)) if batch_size else np.arange(len(examples))
        bs = batch_size or len(examples)
        epoch_loss = 0.0
        for start in range(0, len(order), bs):
            opt.zero_grad()
            loss = torch.zeros((), dtype=torch.float64)
            for i in order[start:start + bs]:
                ex = examples[i]
                e_pred, f_pred = _energy_forces_train(model, ex.batch)
                f_tgt = torch.tensor(np.asarray(ex.forces), dtype=torch.float64)
                loss = loss + w_energy * (e_pred - ex.energy) ** 2 + w_force * ((f_pred - f_tgt) ** 2).mean()
            loss.backward()
            opt.step()
            epoch_loss += float(loss.detach())
        history.append(epoch_loss)
    return history


def predict_energy(model, batch) -> float:
    with torch.no_grad():
        return float(model.energy(batch))
