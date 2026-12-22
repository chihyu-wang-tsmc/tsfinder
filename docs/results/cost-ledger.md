# GPU cost ledger — vendor benchmark

Actual wall-clock from run logs (RTX PRO 6000 Blackwell, B3LYP-D3/def2-TZVP/RI, CUDA MPS enabled
from reaction 5 onward). Started 2026-07-23 because the numbers were scattered across logs and
result docs; earlier entries reconstructed where noted. **Purpose:** honest per-reaction cost for
vendor planning, and the input for estimating the remaining benchmark reactions.

## Per-reaction totals

| reaction | atoms | GPU wall | notes |
|---|---|---|---|
| rxn 4 (acyclic) | 26 | **~12 h** | reconstructed from result docs (pre-crash session): 3 endpoint attempts, drive, refine, 4 certifications, 2 h-sweeps, rotor scan. No MPS for most of it. |
| rxn 5 (4-ring opening) | 27 | **~7.7 h** + TS1 open | endpoints ~0.3 h (lost twice to tmpfs, third run durable) + drive 1.5 h + refine+cert 2.0 h + h-sweep 1.0 h + IRC 0.8 h + failed 1-coord TS1 0.9 h + misc. TS1 v2 running. |
| rxn 6 (6-ring + HCl) | 33 | **~16.9 h** | endpoints+drive 5.4 h (incl. failed acceptance + placement diagnostic 0.6 h) + refine+cert 4.5 h + displace+recert 1.5 h + h-sweep+IRC 3.6 h + first refine OOM'd ~1.9 h lost. |
| IRC retrofits (rxn 4+5) | — | ~1.8 h | the connectivity checks that changed the mechanism story |

**Total vendor-scale compute so far: ~38 GPU-hours** across 3 reactions (+ tooling validation runs
~2 h: M22 diagnostics, M23 benchmark+validation).

## Where the time actually goes (measured)

| operation | 26–27 atoms | 33 atoms |
|---|---|---|
| one gradient (energy+grad SCF) | ~15 s | ~27 s |
| one FD Hessian, sequential | ~41 min | ~89 min |
| one FD Hessian, MPS parallel | ~19 min (4 workers) | ~54 min (2 workers; 4 OOMs) |
| one drive point (restrained FIRE) | ~10–15 min | ~25–30 min |
| certification + h-sweep (5 Hessians) | ~1.7 h | ~4.5 h |

Hessians dominate everything. The h-sweep (4 extra Hessians) exists because finite differences carry
a step-size ambiguity for near-zero modes; an analytic Hessian eliminates it. **Superseded
2026-07-30 (M25):** the analytic Hessian was not broken — we had left `Hessian.grid_response` at its
default `False`, and a fixed grid makes the DFT energy non-translation-invariant. With it on,
certification is 194 s instead of 966 s at 26 atoms and carries no `h` at all, so the h-sweep is
unnecessary on the analytic path. Every cost below was paid at finite-difference rates and should be
read as historical. See `2026-07-30-analytic-hessian-grid-response.md`.

## Scaling estimate for what remains

- rxn 7 (33-atom ring opening, vendor #4): expect **~15–20 h** (same size as rxn 6; fewer
  first-time mistakes, but ring-opening surfaces were the anharmonic ones for Bofill).
- our two chlorosilane eliminations (5–8 atoms, def2-svp acceptable): **~1–2 h each** — small
  systems, and the SiHCl3 precedent ran end-to-end in ~19 min per refine.
- rxn 5 TS1 completion: ~3 h (drive running + refine + certification if an interior top appears).

## Honest overheads not in the per-reaction numbers

- My mistakes with real GPU cost: tangled endpoints (~1 h), noise-floor acceptance testing (~1.5 h),
  wrong drive coordinates rxn 5 (~4 h incl. refine to a wrong saddle), 1-coordinate TS1 (~0.9 h),
  two OOM crashes (~2 h), tmpfs losses (~0.5 h). **Roughly 10 h — a quarter of total spend — went
  to lessons.** They are one-time costs; the rules they bought are in the result docs and memory.
- CPU-side work (fragment embedding, placement search, analysis) is negligible (<1% of wall).
