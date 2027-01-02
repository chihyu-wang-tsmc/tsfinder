# Reaction 6 (33 atoms) + synthesis: all three vendor reactions are stepwise

> **TITLE RETRACTED, 2026-07-31 — reactions 5, 6 and 7 are all CONCERTED.** No intermediate in this
> synthesis survives a Hessian: reaction 6's O–Si adduct is `n_negative = 1` and slides 3.59 Å /
> −1.012 eV; reactions 5 and 7's pentacoordinate silicates are both `n_negative = 2`, and reaction 5's
> slides 5.38 Å / −1.144 eV onto the reactant complex. Reaction 6's barrier is **+0.892 eV**, not
> +1.331, and two published intermediate energies were overstated by an under-converged relaxation
> (rxn 6 +0.230 → +0.030, rxn 7 +0.948 → +0.777). Every one of the three slides 3.3–5.4 Å downhill,
> releasing 0.84–1.14 eV, when relaxed at `fmax_tol = 0.0015`. Reaction 4's contact pair is
> `n_negative = 3` — **four of four intermediates fail**. Reaction 6's *zero* is also `n_negative = 1`,
> and its reactant side is a manifold of three certified basins within 0.044 eV, so **+0.892 eV is a
> lower bound**: against the deepest certified basin (−0.225 eV) it is **+1.117**, and against
> separated reactants **+0.735**. Full account:
> `2026-07-31-uncertified-intermediates-four-mechanisms-retracted.md`.
>
> **Reaction 7 again, 2026-12-31:** it does go in two steps. Its five-coordinate intermediate has been
> found and certified (`n_negative = 0`). The structure described below was not yet that minimum. See
> `2026-12-31-rxn4-goes-in-two-steps.md`.
>
> **Reaction 6 again, 2027-01-02:** so does reaction 6. Its five-coordinate intermediate is certified at
> the level used since 2026-08-25, and the first of the two steps sets the rate. See
> `2027-01-02-rxn3-goes-in-two-steps.md`. The retraction above still holds for reactions 4 and 5.

**Run dates:** 2026-07-22/23 · **Level:** B3LYP-D3/def2-TZVP/RI on GPU (vendor-specified) ·
**System:** vendor reaction 6, (CH₃)₃Si–OH + 6-ring chlorocarbosilane → siloxane-linked ring + HCl
(33 atoms; ring stays intact; third vendor mechanism: Si–Cl/H–O condensation)

## Reaction 6: the saddle

| quantity | value |
|---|---|
| reaction mode | −0.1258 (stable across h = 0.005–0.04, spread 2e-3 relative) |
| soft mode | **−0.0031, REAL** (spread 8e-5 across h — not measurement noise) |
| n_negative | **2 — strictly, this is not a certified index-1 saddle** (see below) |
| fmax | 0.0044 |
| forward barrier (vs reactant complex) | **+1.331 eV** |
| reverse barrier (vs product complex) | +1.613 eV |
| geometry | O5–Si6 1.830 / H27–Cl17 1.640 forming; O5–H27 1.104 / Si6–Cl17 2.780 breaking |

### The honest complication: a genuinely flat HCl-orientation mode

The −0.0031 mode is NOT a spectator rotor (reaction 4's failure mode) and NOT finite-difference
noise (checked at four step sizes: spread 8×10⁻⁵). Its eigenvector carries 71% weight on the
reacting atoms, dominated by the departing Cl17: it is the **orientation of the half-formed HCl**,
which at the TS is only weakly coupled to the rest of the system. Displacing along it and re-refining
lowered the energy by 0.055 eV and shrank the mode (−0.0045 → −0.0031) but did not eliminate it —
the leaving group's orientation is a near-flat, near-degenerate coordinate, and chasing it from
saddle to saddle may not terminate.

**Status under the project's rule:** `n_negative = 1` is not met, so this is reported as a
**candidate saddle on a near-degenerate ridge**, not a certified TS. Physically the distinction is
thin — the soft mode's energy scale (~0.003 eV·Å⁻² curvature; well depths of ~0.01–0.05 eV) is at or
below k_BT at process temperatures (0.026 eV at 300 K), so the HCl orientation is thermally free and
the +1.331 eV barrier is chemically meaningful. Both statements are true; neither is allowed to
soften the other.

### Connectivity (IRC displacement, run BEFORE claiming — the reaction-5 lesson applied)

- **forward → NEITHER endpoint:** a close-contact intermediate at ~~+0.230 eV~~ **+0.030 eV
  (corrected 2026-07-31)** — all original bonds intact (O–H 0.972, Si–Cl 2.116), no new bonds
  (O–Si 2.51 → 2.71 relaxed). Same type as reaction 4's landing point. The species is real; the
  energy was not: the script that produced it (`.scratch/rxn6/hsweep_irc.py:68-78`) computed
  `MinimizeResult.converged` and never printed it, and the landing was still 0.199 eV above the
  basin floor.
- **reverse → the product basin, different conformer** (+0.055 eV): the reaction is complete (O–Si
  1.648 bonded, HCl 1.303 formed, O–H 1.841 and Si–Cl 3.739 broken); only the weakly-bound HCl sits
  in a different orientation than the constructed product complex (hence the 53% fingerprint
  deviation — the classifier's NEITHER is formally right and chemically a conformer distinction).

~~Because the saddle (+1.331 eV) is far above every stationary point on the path (intermediate +0.230,
endpoints 0.000 / −0.28), it is the highest point regardless of the stepwise character, and
**+1.331 eV stands as the overall barrier estimate** with the index-2 caveat above.~~

**Superseded 2026-07-31.** The argument is sound and its premise was wrong: +1.331 is the highest
point *on this channel*, but the channel is not the lowest one. A lower conformer of the same
four-centre TS (O–Si 1.834 / Si–Cl 2.545 / O–H 1.024 / H–Cl 1.824, against this one's
1.830 / 2.780 / 1.104 / 1.640) sits at **+0.892 eV with `n_negative = 1`** — the certified index this
channel never reached. **+0.892 eV is the overall barrier**, and the index-2 caveat is retired: it
described a higher-lying conformer, not the reaction.

### A prediction that failed, instructively

Reaction 6 has the smallest thermodynamic driving force of the three (−0.39 eV vs −1.36 / −2.54), and
by a Hammond argument I predicted the highest barrier. Wrong: +1.331 eV is *below* reaction 4's
+2.015. The error: Hammond reasoning holds within a family sharing an intrinsic barrier; reaction 6
breaks **Si–Cl** where reaction 4 breaks **Si–C**, and the weaker, more polarized Si–Cl bond has a
lower intrinsic barrier that outweighs the thermodynamic handicap. (Marcus decomposition: I accounted
for the driving-force term and ignored the intrinsic term.) Kinetically the HCl-elimination channel
is *easier* than its thermodynamics suggests — likely useful to the vendor.

## Synthesis: the three-reaction picture

| | rxn 4 (26 at., acyclic) | rxn 5 (27 at., 4-ring opening) | rxn 6 (33 at., 6-ring + HCl) |
|---|---|---|---|
| overall barrier | **+2.015 eV** ✅ (→ +1.545, 2026-07-26 audit) | **~+1.2 eV** (TS1≈TS2; → +1.005, audit) | ~~+1.331~~ → **+0.892 eV** |
| reaction energy | −1.36 eV | −2.54 eV | −0.39 eV |
| mechanism | ~~stepwise~~ → intermediate is `n_neg=3` | ~~stepwise~~ → **concerted** | ~~stepwise~~ → **concerted** |
| intermediate | ~~contact pair, +0.405 eV~~ → **n_neg=3**, not a species | ~~**pentacoordinate Si, +1.065 eV**~~ → **n_neg=2; slides 5.4 Å / −1.144 eV to the reactant complex** | ~~contact pair, +0.230 eV~~ → +0.030 eV; the O–Si adduct is n_neg=1, slides 3.6 Å / −1.012 eV |
| connectivity | ✅ IRC | ✅ IRC (TS2) | ✅ IRC (product = conformer) |

~~**The headline finding — worth more than any single barrier:** none of these reactions is the
textbook concerted four-center σ-bond metathesis their atom mappings suggest. All three proceed
through intermediates; reaction 5's is a genuine pentacoordinate silicate, a real chemical species.
For process control this matters more than the numbers: the lever is the stability of the
intermediate (solvent, substituents, Lewis bases all act on it), not the geometry of a concerted TS
that does not exist.~~

**RETRACTED 2026-07-31.** Every intermediate in this synthesis was accepted on a converged force
alone; none was ever Hessian-certified. Under `n_negative = 0`, which a minimum claim requires by the
same standard a TS claim requires 1:

- **rxn 6's** O–Si-associated species: `n_negative = 1`; a free relaxation at `fmax_tol = 0.0015`
  slides it 3.591 Å and releases 1.012 eV. Reaction 6 **is** the concerted four-centre metathesis
  this paragraph said did not exist, at **+0.892 eV**.
- **rxn 5's** pentacoordinate silicate (+1.065 eV), the "real chemical species" the process advice
  was built on: `n_negative = 2` (softest modes −0.00405, −0.00130), and the free relaxation moves it
  **5.375 Å** while releasing **1.144 eV**, landing on the reactant complex at −0.079 eV
  (O9–Si6 1.866 → 3.874). Reaction 5 is **concerted** too — as its own document first claimed, before
  this landing was mistaken for a species.
- **rxn 7's** (+0.948 eV): `n_negative = 2` (softest −0.00326, −0.00131), and its energy is **+0.777**,
  not +0.948 — the geometry was never even saved (`.scratch/rxn7v/finish.py:66` discards it), so it
  had to be regenerated from the certified TS, and regenerating it at a real tolerance corrected the
  number by 0.171 eV. Reaction 7 is concerted as well.

The lesson is not that the chemistry was implausible — pentacoordinate silicates are real, which is
exactly why the claim went unchallenged. It is that `fmax < 0.01` on a 27–33-atom system with soft
torsions is satisfied far above the floor of a long shallow valley, so a converged relaxation is not
evidence of a species. **Nothing anchors a mechanism until it is certified.**

**Certification scorecard (strict):** rxn 4 fully certified (n_neg=1, h-stable, IRC). Rxn 5: TS2
certified; TS1 located only as an upper-bound drive (~+1.57 eV, single-coordinate artefact — needs
the 2-coordinate redo) with TS1 ≈ TS2 ≈ +1.2 eV the working conclusion. Rxn 6: candidate on a
near-degenerate ridge, not certified under the strict rule.

**Scorecard correction, 2026-07-31.** "Strict" was strict about saddles only. Every *intermediate*
here — rxn 4's contact pair (+0.405), rxn 5's pentacoordinate silicate (+1.065), rxn 6's contact pair
(+0.230) and O–Si adduct (+0.846) — passed on a converged force with no Hessian, and **four of four
tested are not minima**: rxn 6's adduct `n_neg=1`, rxn 5's silicate `n_neg=2`, rxn 7's silicate
`n_neg=2`, rxn 4's contact pair `n_neg=3`. Rxn 6 is now
certified: **+0.892 eV, `n_neg=1`, h-stable `{0.005: 1, 0.02: 1, 0.04: 1}`, forward IRC → product,
reverse → reactant side.** Rxn 5's TS1 question is moot if there is no intermediate to have a TS1
*to*: with `n_neg = 2` at +1.065, the "barrierless step 1 ending at the intermediate" may be a
monotone climb toward the single TS, exactly as reaction 6's turned out to be.

**Barrier ordering vs intuition:** thermodynamic driving force ordering (5 > 4 > 6) does NOT predict
the barrier ordering (5 < 6 < 4). Intrinsic-barrier differences (Si–Cl vs Si–C cleavage, ring strain
release) dominate. My own cross-system predictions ran 1-for-4 over these three reactions;
within-system interpolations ran 2-for-2. The pipeline's measurements, not chemical intuition, carry
the conclusions.

## Methodology notes

- **Eigenvector reading is now load-bearing:** the same symptom (n_neg=2, soft mode ~−0.003) had
  three different causes across the three reactions — a spectator SiCl₃ rotor (rxn 4, fixed by a
  3-min torsion scan), sub-resolution noise (rxn 5, dismissed by the h-sweep), and a genuinely flat
  leaving-group orientation (rxn 6, real and reported). Pattern-matching the fix from the previous
  reaction would have been wrong twice.
- **M23's OOM auto-degradation earned its keep** (33 atoms at 4 workers OOMs even alone; the ladder
  dropped to 2 and continued — after two earlier runs died exactly this way).
- 33-atom cost reality: Hessian ≈ 54 min (2 workers + MPS), refine + certification + h-sweep + IRC
  ≈ 1.5 GPU-days for this reaction.
