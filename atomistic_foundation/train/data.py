"""Bridge pipeline Records to training examples, with correct force-unit conversion.

Record forces are Ha/Bohr (from compute_gradient); positions and the model are in Angstrom, so
target forces must be converted to Ha/Angstrom before force-matching — otherwise the loss mixes
length units. This is the M0-flagged unit debt, resolved at the training boundary.
"""
from __future__ import annotations
import numpy as np
from ..pipeline.adapters import record_to_batch
from .loop import TrainExample

BOHR_PER_ANGSTROM = 0.52917721


def record_to_example(record, refs: dict | None = None) -> TrainExample:
    forces_ha_ang = np.asarray(record.forces, dtype=float) / BOHR_PER_ANGSTROM
    energy = float(record.energy)
    if refs is not None:
        energy = energy - sum(refs[a[0]] for a in record.atoms)   # per-element reference offset
    return TrainExample(batch=record_to_batch(record), energy=energy, forces=forces_ha_ang)
