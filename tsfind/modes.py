"""Which way does a negative mode move the atoms? The direction check behind a saddle verdict.

`n_negative == 1` proves a geometry is a saddle. It does not say a saddle of WHAT: a methyl group
standing on its own rotational barrier is index 1 as well. The eigenvector says, and the Hessian
that settled the count already contains it, so asking costs nothing.

The question is put directly. A reaction is the direction in which every breaking bond lengthens
while every forming bond shortens; `alignment` is the overlap of the mode with that direction, 0 to
1. The measurements below are in docs/results/2026-12-23-mode-direction-check.md.

**Why the share of the motion on the reacting atoms is not the criterion.** That share is what this
project has quoted since its first vendor-scale transition state, and it is still recorded, but it
answers WHERE and not WHICH WAY. A half-formed HCl or H2 turning in place had 71 % and 98 % of its
motion on the reacting atoms while the mapped bonds barely exchanged.

**Reported, never gated on.** Certification is `n_negative` plus connectivity, and nothing here
changes either. Nor can it replace the IRC: reaction 6's conformer s0 moves all four mapped bonds
the right way (measured at B3LYP), and at the current standard its path falls back to the reactant
on both sides.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Alignment at or above which a mode counts as "along the reaction": the middle of the range
#: (0.20-0.30) that separates best on 381 published transition states this project had no hand in.
MIN_ALIGNMENT = 0.25
#: How many atoms to name when saying what a mode moves.
N_MOVERS = 4


@dataclass(frozen=True)
class ModeDirection:
    """One Hessian mode, described by what it does to the reaction's bonds."""

    eigenvalue: float                    # Ha/A^2
    alignment: float                     # 0..1, overlap with the reaction direction: the criterion
    reacting_share: float                # 0..1, share of the motion on the reacting atoms
    breaking: dict[str, float]           # bond -> A it lengthens per A moved along the mode
    forming: dict[str, float]            # same; negative = shortens, which is what forming means
    movers: tuple[str, ...]              # the atoms that move most, largest first

    @property
    def along_reaction(self) -> bool:
        return self.alignment >= MIN_ALIGNMENT

    def text(self) -> str:
        """Two lines for a log: the reading, then the evidence for it."""
        bonds = [f"{kind} " + ", ".join(f"{bond} {change:+.2f}" for bond, change in group.items())
                 for kind, group in (("breaking", self.breaking), ("forming", self.forming)) if group]
        if not self.along_reaction:
            bonds.insert(0, f"moves mostly {', '.join(self.movers)}")
        return (f"mode {self.eigenvalue:+.4f} is {'' if self.along_reaction else 'NOT '}along the "
                f"reaction (alignment {self.alignment:.2f}, {self.reacting_share:.0%} of the motion "
                f"on the reacting atoms)\n    {'; '.join(bonds)}")

    def record(self) -> dict:
        """JSON-ready, for result.json."""
        return dict(eigenvalue=round(self.eigenvalue, 4), along_reaction=self.along_reaction,
                    alignment=round(self.alignment, 3),
                    reacting_share=round(self.reacting_share, 3),
                    breaking={bond: round(change, 3) for bond, change in self.breaking.items()},
                    forming={bond: round(change, 3) for bond, change in self.forming.items()},
                    movers=list(self.movers))


def describe_mode(rx, x, v, eigenvalue: float) -> ModeDirection:
    """Describe the Cartesian mode `v` at geometry `x` in terms of the bonds `rx` breaks and forms.

    An eigenvector has no sign, so the mode is reported in the sense that runs the reaction forward.
    """
    p = np.asarray(x, float).reshape(-1, 3)
    d = np.asarray(v, float).reshape(-1, 3)
    d = d / np.linalg.norm(d)

    def unit(a: int, b: int) -> np.ndarray:
        r = p[a - 1] - p[b - 1]
        return r / np.linalg.norm(r)

    reaction = np.zeros_like(p)          # breaking bonds lengthen, forming bonds shorten
    for pairs, sign in ((rx.breaking, +1.0), (rx.forming, -1.0)):
        for a, b in pairs:
            reaction[a - 1] += sign * unit(a, b)
            reaction[b - 1] -= sign * unit(a, b)
    overlap = float(np.sum(d * reaction) / np.linalg.norm(reaction))
    if overlap < 0:
        d, overlap = -d, -overlap

    def changes(pairs) -> dict[str, float]:
        return {"-".join(f"{rx.symbols[i - 1]}{i}" for i in (a, b)):
                float(unit(a, b) @ (d[a - 1] - d[b - 1])) for a, b in pairs}

    motion = np.sum(d ** 2, axis=1)
    reacting = sorted({i - 1 for pair in rx.changing for i in pair})
    return ModeDirection(
        eigenvalue=float(eigenvalue), alignment=overlap,
        reacting_share=float(motion[reacting].sum()),
        breaking=changes(rx.breaking), forming=changes(rx.forming),
        movers=tuple(f"{rx.symbols[i]}{i + 1}" for i in np.argsort(-motion)[:N_MOVERS]))
