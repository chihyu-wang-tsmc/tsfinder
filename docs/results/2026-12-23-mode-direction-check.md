# `n_negative == 1` says saddle, not saddle of *what* — the mode-direction check

**Date:** 2026-12-23 · **Code:** `tsfind/modes.py` · **Scripts:** `research/study/p18_mode_direction.py`
(CPU, ~5 min on 4 cores; prints the GFN2-xTB tables from `data/mode_direction_survey.npz` in a
second) and `p18b_reference_mode.py` (the reference level, on CPU) · **Level:** the statistics rest on
GFN2-xTB Hessians at stored geometries, **not DFT**; two of the delivered transition states were then
checked at the reference level. What is borrowed from GFN2-xTB is the direction of a mode, never a
count.

> **The claim.** One number tells the reaction mode of a transition state from its other soft modes:
> the overlap of the mode with "breaking bonds lengthen, forming bonds shorten". On published
> transition states it misses 2.4 % of 372 reaction modes and lets through 0.8 % of 4 206 others.
> The number this project has quoted until now, the share of the motion on the reacting atoms, makes
> about five times as many errors even at its best threshold.

## The gap

Take the reactant complex of `rxn7_dehydro_54`, turn one ethyl CH₃ by 60° and refine. The result is
converged (fmax 0.0009), has exactly one negative mode (−0.0019), and `tsfind verify --surface gfn2`
prints `TRANSITION STATE`. It is a methyl group standing on its rotational barrier
(`data/rxn7_dehydro_54_methyl_rotor_gfn2.npz`). The count is right; it answers a different question.
Which way the mode moves was already in the Hessian that produced the count, and was thrown away.

At least four times someone here had to open an eigenvector by hand to find out: the SiCl₃ rotor of
the first vendor-scale TS (2026-07-20), reaction 6's half-formed HCl (2026-07-23), the dispute over
its conformer s0 (2026-08-13, adjudicated with `p12`), and the NEt rotor of the dehydrocoupling
(2026-09-07, `p17b`). Now every certification says it.

## The measure

`alignment = |v · g| / |g|`, where `v` is the mode and `g` the gradient of (sum of the breaking bond
lengths − sum of the forming ones). 1 means the mode is exactly the bond exchange, 0 that it leaves
those bonds alone.

The sample is Reaction-QM (B3LYP-D3 geometries): 200 reactions drawn at random plus 200 more drawn
from those containing silicon. 19 are pure bond cleavages with nothing forming and drop out; at 9
more GFN2-xTB has no negative mode at the B3LYP geometry, so there is no reaction mode to read. That
leaves 372 reaction modes and 4 206 other soft modes (eigenvalue < 0.02 Ha/Å²).

| criterion | reaction modes missed | other soft modes let through | sum |
|---|---|---|---|
| alignment ≥ 0.15 | 0.3 % | 4.7 % | 4.9 % |
| alignment ≥ 0.20 | 1.3 % | 2.1 % | 3.4 % |
| **alignment ≥ 0.25 (adopted)** | **2.4 %** | **0.8 %** | **3.2 %** |
| alignment ≥ 0.30 | 2.7 % | 0.3 % | 3.0 % |
| alignment ≥ 0.35 | 4.6 % | 0.2 % | 4.7 % |
| share of the motion ≥ 0.10 | 0.3 % | 65.0 % | 65.2 % |
| share of the motion ≥ 0.50 (its best) | 9.1 % | 5.3 % | 14.4 % |

0.20 to 0.30 is a plateau; 0.25 is its middle, not a tuned value. Mass-weighting the modes first, as
a frequency printout does, separates slightly worse (4.2 % at its best threshold, 0.18).

**Why the share fails.** It says where the motion is, not which way it goes. The dehydrocoupling's
half-formed H₂ turning in place has 98 % of its motion on the reacting atoms and an alignment of
0.11; reaction 6's half-formed HCl had 71 % (DFT, 2026-07-23) and had to be recognised by eye.

## On this project's own geometries

| geometry | strongest mode | alignment | share | next best alignment | next best share |
|---|---|---|---|---|---|
| rxn1_acyclic_26 `rxn4_ts_rotor` | −0.1434 | 0.87 | 88 % | 0.06 | 32 % |
| rxn1_acyclic_26 `rxn4_ts_s0_corrected` | −0.1230 | 0.82 | 86 % | 0.04 | 48 % |
| rxn1_acyclic_26 `rxn4_ts_s0` (vendor level) | −0.1501 | 0.84 | 89 % | 0.04 | 40 % |
| rxn2_ring4_open_27 `rxn5_ts_verified` | −0.0632 | 0.71 | 77 % | 0.06 | 36 % |
| rxn2_ring4_open_27 `rxn5_ts_s2_corrected` | −0.0483 | 0.64 | 74 % | 0.09 | 34 % |
| rxn2_ring4_open_27 `rxn5_ts_s2` (vendor level) | −0.0712 | 0.70 | 78 % | 0.07 | 33 % |
| rxn3_ring6_elim_33 `rxn6_ts_candidate` | −0.0442 | 0.84 | 87 % | 0.09 | 62 % |
| rxn3_ring6_elim_33 `rxn6_ts_s4_certified` | −0.0108 | 0.56 | 63 % | 0.12 | 28 % |
| rxn3_ring6_elim_33 `rxn6_ts_s4` (vendor level) | −0.0098 | 0.54 | 63 % | 0.13 | 27 % |
| rxn4_ring6_open_33 `rxn7v_ts_verified` | −0.0910 | 0.77 | 83 % | 0.02 | 19 % |
| rxn4_ring6_open_33 `rxn7v_ts_s0_corrected` | −0.0811 | 0.75 | 83 % | 0.04 | 31 % |
| rxn4_ring6_open_33 `rxn7_ts_s0` (vendor level) | −0.1057 | 0.79 | 85 % | 0.03 | 30 % |
| rxn7_dehydro_54 `certified_s4` (index 2 on DFT) | −0.0962 | 0.82 | 95 % | 0.11 | 98 % |
| rxn7_dehydro_54 `rxn7_dehydro_54_ts_certified` | −0.0943 | 0.80 | 94 % | 0.12 | 98 % |
| *not a TS:* rxn7_dehydro_54 `certified_s2` (index 4 on DFT) | −0.0009 | 0.21 | 40 % | 0.24 | 50 % |
| *not a TS:* rxn7_dehydro_54 methyl rotor | −0.0019 | 0.06 | 4 % | 0.26 | 63 % |

Every reaction mode reads as the reaction, and none of the 358 other soft modes at those 14
geometries does (highest: 0.13).

**The reference level, from numbers already published here.** Reaction 6 at B3LYP (the table of
2026-08-13): s4's four bond derivatives give an alignment of 0.51, against 0.56 from GFN2-xTB at the
same geometry; s0's give about 0.32, with |g| taken from s4 because s0's geometry is not archived.
The NEt rotor had 0.3 % of its motion on the reacting atoms, and alignment cannot exceed the square
root of the share, so it is at most 0.055.

## What it does not do

- **It gates nothing.** The verdict is still `n_negative` plus connectivity: same candidates, same
  walk, same champion, pinned by `tests/tsfind/test_mode_direction.py`. Making it a criterion of
  stage 5 is a decision for the team, and the numbers above are the case for or against.
- **It does not replace the IRC.** Reaction 6's s0 moves all four bonds the right way (0.32, B3LYP)
  and at the current standard its path falls back to the reactant on both sides.
- **It is weakest where modes are weakest.** 7 of the 9 missed reaction modes are softer than
  −0.01 Ha/Å²; of the 335 stiffer than that, 2 are missed. And among the 64 *negative* modes beyond
  the first, 10 score 0.25 or more. A soft mode's alignment is a hint, whichever way it points.
- **On a learned surface it inherits the resolvability floor**: below |λ₁| = 0.05 the direction is as
  doubtful as the rest of the screen, which is why such a candidate is still `unresolved`.

## At the reference level

A whole DFT Hessian at this size wants a large GPU, and this was written without one. The direction of
the strongest mode does not need the whole Hessian: `p18b_reference_mode.py` gets it from six
Hessian-vector products, started from the GFN2-xTB mode, at wB97X-D3(BJ)/6-311+G(d,p) on PySCF's CPU
path (4 cores: 40 min at 26 atoms, 80 min at 33).

| transition state | mode | alignment | share | Å per Å along the mode | overlap with the GFN2-xTB mode | cm⁻¹ here | cm⁻¹ published |
|---|---|---|---|---|---|---|---|
| rxn1_acyclic_26 `rxn4_ts_s0` | −0.4055 | 0.79 | 85 % | O–H +0.72, Si–C +0.44, O–Si −0.16, C–H −0.88 | 0.98 | −1261 | −1257 |
| rxn3_ring6_elim_33 `rxn6_ts_s4` | −0.0538 | 0.51 | 67 % | O–H +0.13, Si–Cl +0.77, O–Si −0.16, Cl–H −0.39 | 0.99 | −147 | −142 |

Both move along their reaction, all four bonds the right way, and rxn3 is the transition state that
scores lowest in the table above. GFN2-xTB has these two curvatures wrong by factors of 2.7 and 5.5
and the directions right, which is the assumption every other table here rests on.

The imaginary frequency is the check on the exercise itself. It comes out of the same products,
mass-weighted, and has to land on the published one, from a full analytic Hessian on a GPU. It does,
to 0.3 % for rxn1 and to 3 % (5 cm⁻¹) for the soft mode of rxn3.

Three of those 5 cm⁻¹ are the integration grid. PySCF's CPU gradient leaves out, by default, that the
grid moves with the atoms; the energies include it, and along the same mode they give −144. Halving the
step changes neither number (`curvature_check` in the archive), and on SiHCl₃ setting
`grid_response = True` closes the gap. The other 2 cm⁻¹ were not traced. None of this touches the
direction. But the gap is 0.0015 Ha/Å², more than the 0.001 that decides a count: a reason not to count
soft modes from finite differences of this gradient. The analytic Hessian has the response switched on.

**This certifies nothing.** The iteration finds a negative mode and is blind to any others. That it is
*the* reaction mode here rests on the published count of one.

With a whole DFT Hessian the check has run on two small transition states (start geometries and
settings: the slow tests `test_dft_classifies_ml_ts_and_minima_controls` and
`test_dft_refines_sihcl3_with_hessian_updates`), and not yet at vendor scale:

| reaction | level | strongest mode | alignment |
|---|---|---|---|
| HCN → HNC | PBE/STO-3G | −0.488 | 0.99 |
| SiHCl₃ → SiCl₂ + HCl | PBE/def2-SVP | −0.288 | 0.79 (Si–H +0.48, Si–Cl +0.63, H–Cl −0.87) |

What that would add is the modes beyond the first, in one analytic Hessian per champion:

```bash
python -m tsfind.cli verify deliverable/vendor-level-wb97x/rxn6_ts_s4.xyz --reaction rxn3_ring6_elim_33
```

## What would falsify it

A certified, IRC-connected transition state whose reaction mode scores below 0.25 on DFT, or a
rotating group that scores above it. Either one, and the threshold or the measure is wrong.
