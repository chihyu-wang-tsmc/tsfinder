# Archived geometries

Every `.npz` here is the geometry a dated document in `docs/results/` computed its numbers from,
saved so a claim can be re-checked without re-running the search that produced it. Each file
carries its own `note` field; **read it before using the file** — it states what the geometry is and
what it is referenced to.

```python
import numpy as np
d = np.load("docs/results/data/rxn7_dehydro_54_ts_certified.npz", allow_pickle=True)
print(d["note"].item(), d["n_neg"].item(), d["e"].item())
```

## Two traps

**1. Filenames use the pre-2026-09-04 numbering.** The four vendor reactions were reactions 4–7 in
the old family numbering and are rxn1–rxn4 now. Atom count is the reliable discriminator:

| file prefix | atoms | current name |
|---|---|---|
| `rxn4_*` | 26 | `rxn1_acyclic_26` |
| `rxn5_*` | 27 | `rxn2_ring4_open_27` |
| `rxn6_*` | 33 | `rxn3_ring6_elim_33` |
| `rxn7_*`, `rxn7v_*` | 33 | `rxn4_ring6_open_33` |
| `rxn7_dehydro_54_*` | 54 | `rxn7_dehydro_54` — **batch 2, a different reaction** |
| `rxn3_ring6_elim_33_*` | 33 (its two reactants alone: 15 and 18) | `rxn3_ring6_elim_33` — new name, vendor's level, 2026-12-28 |

The row before the last is the collision to watch: `rxn7_reactant_basin_certified.npz` (33 atoms) belongs to
today's *rxn4*, while `rxn7_dehydro_54_ts_certified.npz` (54 atoms) belongs to today's *rxn7*.
`tsfind.reactions.ALIASES` resolves the old names in code; nothing renames these files.

**2. Most of these are B3LYP-era and their energies do not compare to current ones.** The
acceptance standard changed on 2026-08-25 to the vendor's wB97X-D3(BJ)/6-311+G(d,p) and everything
was re-certified; certificates do not transfer across levels. Anything archived before that date is
`b3lyp-d3(bj)/def2-tzvp` unless its note says otherwise. Concretely: `rxn6_ts_s4_certified.npz`
holds the geometry behind the **retired** +0.892 eV B3LYP barrier, and s4 is no longer that reaction's
champion either (`../2026-12-28-rxn3-s0-is-the-transition-state.md`). Since 2027-01-02 neither is s0:
`rxn3_ring6_elim_33_ts_s0_refined.npz` is a certified transition state of that reaction, but the lowest way
goes over another one, whose coordinates are not archived here
(`../2027-01-02-rxn3-goes-in-two-steps.md`).

**The current, vendor-level certified geometries and numbers live in
`deliverable/vendor-level-wb97x/`** (`expected_values.json` plus one `.xyz` per champion, also in
old numbering). Use those for anything vendor-facing; use this directory for reproducing a dated
document.

## Reproducing a verdict

`n_neg` in these files is the archived verdict, not a live one. To re-derive it at the current
standard:

```bash
uv run --extra dev --extra gpu python -m tsfind.cli verify <geometry>.xyz
```

That is the whole acceptance test: `n_negative == 1` from an analytic Hessian at the reference
level. It will disagree with a B3LYP-era archive when the two levels genuinely disagree — which is
the point of having re-certified.
