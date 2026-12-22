"""Adapters wiring the M0 pipeline: sampled geometry -> Species, Record -> model Batch."""
from __future__ import annotations
import numpy as np
from ts_finder.io.species import Species
from .sampler import SampledGeom
from .record import Record
from ..model.pes_model import build_batch, Batch


def species_from_sampled(seed: Species, sampled: SampledGeom) -> Species:
    """A sampled geometry is a coordinate variant of `seed`: same elements, charge, mult.

    Charge/mult are inherited from the seed (the sampler only moves atoms), so INV-1 parity
    validation in Species.__post_init__ passes by construction. Raises if the sampled atoms'
    elements do not match the seed (a sampler must never change chemistry).
    """
    seed_elems = [a[0] for a in seed.atoms]
    samp_elems = [a[0] for a in sampled.atoms]
    if seed_elems != samp_elems:
        raise ValueError(f"element mismatch: seed {seed_elems} vs sampled {samp_elems}")
    return Species(charge=seed.charge, mult=seed.mult, atoms=tuple(sampled.atoms))


def record_to_batch(record: Record) -> Batch:
    """Split a labeled Record into the (symbols, positions, electronic_feat) the model wants."""
    symbols = [a[0] for a in record.atoms]
    positions = np.array([a[1:] for a in record.atoms], dtype=float)
    return build_batch(symbols, positions, np.asarray(record.electronic_feat))
