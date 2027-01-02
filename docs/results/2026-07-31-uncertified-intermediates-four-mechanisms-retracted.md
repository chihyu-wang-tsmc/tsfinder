# Uncertified intermediates: four vendor mechanisms retracted

**Date:** 2026-07-31 · **Level:** B3LYP-D3(BJ)/def2-TZVP/RI on GPU · **Systems:** vendor reactions
4–7 (26–33 atoms) · **Supersedes:** the mechanism claims of `2026-07-24-benchmark-final.md`,
`2026-07-28-conformer-audit-final.md`, `2026-07-23-rxn6-and-stepwise-mechanism-synthesis.md` and
`2026-07-22-rxn5-ring-opening-ts.md`.

> **Correction, 2026-12-31: reaction 7 does have a five-coordinate intermediate.** It is a minimum with
> `n_negative = 0` on two integration grids, at the level of this document and at the current one
> (`2026-12-31-rxn4-goes-in-two-steps.md`; reaction 7 is `rxn4` there).
>
> - **What does not stand:** "reaction 7 is concerted", "the pentacoordinate intermediate does not
>   exist" where it is said of reaction 7, and the step from one structure that fails the test to "there
>   is no such species". The structure tested here had stopped 0.162 eV above the minimum, outside its
>   well, and slid away from it.
> - **What stands:** the rule that a minimum needs `n_negative = 0`, the verdict on the four structures
>   that were tested, the barrier of reaction 7, and the withdrawal of the process advice. s0 is still the
>   highest point of reaction 7, so it still sets the rate.
>
> **Correction, 2027-01-02: reaction 6 has one as well**, at the current level and on a way that does not
> go over s4, next to which this document looked (`2027-01-02-rxn3-goes-in-two-steps.md`; reaction 6 is
> `rxn3` there). "Reaction 6 is concerted" and "no pentacoordinate minimum" do not stand as statements about
> the reaction. Whether the minimum exists at the level of this document too has not been tested. For
> reactions 4 and 5 no intermediate has been found.
>
> The text below is left as it was written.

## Result

The work began as one task — clear the caveat on reaction 6, the single vendor number still shipping
with a warning — and the caveat cleared in the opposite direction from the one being sought: not by
confirming +1.331 eV, by replacing it. Chasing *why* then invalidated a mechanism claim across the
whole vendor set.

**Reaction 6:**

| | published | **revised** |
|---|---|---|
| barrier | +1.331 eV (candidate, n_neg=**2**, caveat attached) | **+0.892 eV** (n_neg=1, certified) |
| mechanism | stepwise via a contact/pentacoordinate intermediate | **concerted four-centre metathesis** |
| contact intermediate | +0.230 eV | **+0.030 eV** (the species is real; the energy was wrong) |
| pentacoordinate intermediate (+0.846) | assumed a minimum | **not a species: n_neg=1, slides 3.59 Å / −1.012 eV** |

Its single-conformer overestimation is therefore **0.44 eV**, inside the family's measured
0.20–0.47 eV range. Reaction 6 was never the outlier the audit took it for; it was mis-measured.

**The whole vendor set:** no intermediate anywhere in the benchmark had ever been Hessian-certified.
All four have now been tested and **not one is a minimum** — `n_negative` = 1, 2, 2 and 3. So the
benchmark's headline finding, *"none of these reactions is the concerted four-centre metathesis the
atom mappings suggest; all are stepwise, and both ring openings proceed through a genuine
pentacoordinate silicate"*, is **retracted in full**. The atom mappings were right.

The barriers survive — those were certified saddles throughout, and the one that moved (reaction 6,
+1.331 → +0.892) moved because a *saddle-side* conformer gate misfired, not because of this. What
does not survive is every mechanistic statement built on the intermediates, including the process
advice that the lever is intermediate stability rather than TS geometry.

The barrier *values*, though, are now lower bounds. The reactant-complex zeros were never certified
either, and that error runs the opposite way: a reactant-side structure deeper than the published
zero has turned up under **all four** reactions (0.064–0.181 eV), and a zero that is too high
understates its barrier. See "the zeros were never certified either" below.

## The defect: `MinimizeResult.converged` computed and never read

`fire_minimize` has always returned `.fmax` and `.converged`. Nothing forced a caller to look at
them, and five scripts didn't. One of them published a number:

`.scratch/rxn6/hsweep_irc.py:68-78` relaxes the IRC landing and prints only `dE`. Its result went
into the docs as "contact intermediate at +0.230 eV." Re-relaxed properly, the same geometry sits at
**+0.030 eV** — 0.199 eV released while moving only 0.072 Å RMSD. The species itself is real (0.491 Å
RMSD from the reactant complex, O–Si 2.71 vs 3.41, H–Cl 2.265 vs 4.07); only its energy was wrong.

Audit of every script with unreported convergence:

| script | consequence |
|---|---|
| `.scratch/rxn6/hsweep_irc.py` | **published a wrong number** (+0.230 → +0.030) |
| `.scratch/rxn6/place_diag.py` | converged in 32/300 iterations at `fmax_tol=0.005`, so it is clean **on this defect**. It fixes the **zero** of every rxn 6 barrier, which is why it was checked first — but see "the zeros were never certified either" below: converging is not the same as being a minimum, and that is the whole lesson here. |
| `.scratch/rits/champions.py` | produced the +0.846 "intermediate" (superseded below) |
| `.scratch/rxn7v/finish.py` | worst provenance: prints neither `fmax` nor `converged`, **and discards the geometry**. Sole source of rxn 7's published +0.948, which is really +0.777 — and `n_neg = 2`. |
| `.scratch/rits/rxn6_link.py` | aborted; produced nothing |

`rxn4`'s +0.405 is unaffected: `.scratch/irc_rxn4.log` shows `forward: fmax->0.0083 (CONV) it=44`.

**Library fix, committed as `7dc1053`:** `fire_minimize` now raises `UnconvergedMinimization` when it
returns above tolerance. A warning, not an exception — not converging is a legitimate outcome, and
the caller must be able to proceed, just not unaware. Two regression tests
(`test_unconverged_result_warns`, `test_converged_result_does_not_warn`) pin it.

## Force convergence is not stationarity

The harder lesson, and the one that actually decided this reaction: **the fix above is necessary and
not sufficient.** Reaction 6's reverse-IRC landing *did* converge — `fmax=0.0057` against a `0.006`
tolerance, 27 iterations, reproduced by two independent runs landing 0.012 Å apart. It was still not
a minimum:

```
free relaxation at fmax_tol=0.0015 →  E = −0.181 eV   fmax 0.00148  converged  114 iterations
                                      moved 3.591 Å (norm), released 1.012 eV
                                      O–Si 1.950 → 3.367
```

On a 33-atom system with soft torsions, `fmax < 0.006` is satisfied far above the floor of a long
shallow valley. Certified stationary points on this system run fmax ≈ 0.004–0.006 *at the floor* —
the same number means both things, so it distinguishes neither.

**The remedy is a Hessian, not a tighter force tolerance.** A minimum claim needs `n_negative = 0`,
exactly as a TS claim needs `n_negative = 1`. This is now the rule; it had been applied to saddles
only, and the asymmetry is what let a non-existent intermediate anchor a published mechanism.

## The pentacoordinate "intermediate" does not exist

Two independent tests, one spectral and one behavioural, designed to disagree if the species were
real. Analytic Hessian (M25, `grid_response=True`) at two independently obtained geometries:

| geometry | E (eV) | n_negative | softest six modes |
|---|---|---|---|
| audit's saved intermediate | +0.846 | **1** | `−9.80e-03, −1.0e-05, 3.1e-04, 2.5e-03, 3.3e-03, 3.5e-03` |
| tight reverse-IRC landing | +0.830 | **1** | `−1.205e-02, 7.6e-05, 3.2e-04, 2.7e-03, 3.3e-03, 3.6e-03` |

Both say first-order saddle. The free relaxation above says the same thing behaviourally: it slides
3.59 Å downhill and breaks the O–Si contact. The species is a **shoulder** on the association slope,
and an under-converged relaxation stopped on it.

Two restrained drives confirm there is no well anywhere along that coordinate — both monotone, every
point converged at `fmax ≈ 0.006`, continuous (adjacent-image RMSD 0.015–0.100 Å, no basin hop):

```
outward, from the adduct (O–Si 1.93 → 3.15):
  +0.846 +0.707 +0.643 +0.565 +0.484 +0.408 +0.379 +0.288 +0.267 +0.189 +0.186 +0.058 +0.030
inward, from the contact pair (O–Si 2.71 → 1.86):
  +0.030 +0.158 +0.244 +0.345 +0.441 +0.559 +0.688 +0.867
```

Monotone in both directions, from both ends, meeting in the middle: **no association barrier and no
pentacoordinate minimum.** s4 (+0.892) is the only stationary point between reactants and products.

## The audit rejected s4 by 0.01 Å

`champions.py:56-58` decides connectivity on four distances `(b1, b2, f1, f2) = (O–H, Si–Cl, O–Si, H–Cl)`:

```python
made   = f1 < 2.2 and f2 < 1.6      # product side: new bonds formed
intact = f2 > 2.0 or  f1 > 2.5      # reactant side: old bonds still there
verdict = "CONNECTS" if (made and intact) else "NOT the reaction TS (conformer saddle)"
```

| champion | landing core `[O–H, Si–Cl, O–Si, H–Cl]` | `intact` |
|---|---|---|
| rxn 5 s2 (rev) | `[0.97, 2.04, 1.84, 2.11]` | ✓ 2.11 > 2.0 |
| rxn 7 s0 (fwd) | `[0.97, 1.98, 1.84, 2.15]` | ✓ 2.15 > 2.0 |
| **rxn 6 s4 (rev)** | `[0.99, 2.29, 1.93, 1.99]` | ✗ **1.99 > 2.0 fails by 0.01 Å** |

Not a double standard — the same rule, the same threshold, missed by 0.01 Å on a geometry that had
stopped on a slope. Relaxed at `fmax_tol=0.0015` the same landing is `[0.962, 2.077, 3.367, 2.454]`:
`f2 = 2.454 > 2.0` ✓ and `f1 = 3.367 > 2.5` ✓, both clearing by wide margins. Forward already passed
`made` (`[1.87, 3.77, 1.64, 1.30]`, dE −0.389 eV, HCl formed and Si–Cl broken).

**Under the audit's own unmodified criterion, s4 CONNECTS.** What rejected it was 0.46 Å of missing
relaxation, not chemistry.

## s4 is the reaction TS

| | value |
|---|---|
| barrier | **+0.892 eV** vs the published reactant complex |
| n_negative | **1**, analytic Hessian; h-sweep `{0.005: 1, 0.02: 1, 0.04: 1}` |
| lowest modes | `−0.04525, +0.00019, +0.00064, +0.00227` (audit's FD gave −0.045) |
| geometry | O–Si 1.834 / Si–Cl 2.545 / O–H 1.024 / H–Cl 1.824 |
| forward IRC | −0.416 eV, the product (O–Si 1.636, Si–Cl 3.914, HCl 1.296) |
| reverse IRC | reactant side (O–Si 3.367 after full relaxation) |

s4's geometry is the same four-centre type as the published +1.331 channel
(1.830 / 2.780 / 1.104 / 1.640) — an **earlier, lower conformer of the same transition state**, less
advanced in H transfer and Si–Cl cleavage. The published channel is `n_neg = 2`; this one is 1. The
+1.331 number was a higher-lying conformer of the TS that was never displaced by an ensemble search
because the audit's connectivity gate rejected the better one.

## Caveat that ships with the number — now resolved

The caveat this section originally carried ("the reactant-side zero is uncertain by ≤0.18 eV pending
certification") has been closed. `.scratch/zero_close.py` certified the reactant-side basins of all
four reactions (`n_neg = 0`, held under a free relaxation; where the first landing was still a
saddle, it was walked off the softest negative mode and re-relaxed until it certified). Reaction 6's
deepest certified basin is **−0.225 eV** — deeper than the −0.181 eV this section flagged — so
**reaction 6's complex-referenced barrier is +1.117 eV, not +0.892**. The revision from +1.331 and
the zero correction move in opposite directions and roughly halve each other; the net is ≈0.2 eV
below the published +1.331, not the 0.44 eV that the saddle correction alone suggested.

## Methods that failed, with the measurement that killed each

Recorded because each looked reasonable in advance:

| approach | why it failed |
|---|---|
| linear interpolation between the two basins | 0.121 Å atom collisions |
| permutation-matched linear interpolation | still 0.27 Å minimum pair distance |
| per-image IDPP | min pair 0.977 Å is safe, but a genuine discontinuity sits at t≈0.46 — max step 2.23/1.74/1.70 Å at N=21/41/61, so densification does not close it |
| IDPP-NEB | unbounded along per-image rigid zero modes |
| chained relaxed scan at `fmax_tol=0.03` | ≈1.4 eV of unreleased strain; the tight rerun plateaus at +0.186 where separated fragments sit at +0.170, the loose one climbed to +1.565 |
| tight inward drive as the linkage path | wrong driving coordinate: Si–Cl never elongated (2.09→2.14 against the adduct's 2.287) and permutation-invariant RMSD to the adduct stayed 1.327→1.324 throughout |

Two hypotheses stated and then retracted on measurement, recorded so they are not re-proposed:

- **M24 SCF warm start** as the source of the +0.846/+0.707 contradiction. Excluded by reading
  `ts_finder/method/backends_gpu.py:54-62`: `dm0` reaches the backend only through `parallel.py`'s
  finite-difference gradient map, so every drive single point is cold-started — and both energies
  came from the same process.
- **A conformer basin hop mid-scan.** Excluded by measurement: drive RMSD to the adduct grows
  smoothly 0.100 → 0.450 Å with adjacent steps 0.015–0.100 Å.

## Permutation invariance, and a retracted structural claim

`E(P·x) = E(x)` exactly, for any permutation P of identical nuclei. Index-wise RMSD therefore
overstates structural difference, and an earlier conclusion built on it — "the contact pair and the
adduct are different conformers requiring Cl exchange and methyl rotation," evidenced by 20 of 33
atoms having a nearer same-element partner at a different index — **was invalid**. Hungarian
assignment within each element class, alternated with Kabsch (`.scratch/permrmsd.py`), cuts the RMSD
from 2.45 Å to **1.33 Å**, and the residual is entirely spectator backbone.

Also corrected: the "14.08 Å apart" figure from an earlier session was `|x_a − x_b|`, the 99-dimensional
norm, not an RMSD. The meaningful numbers are 2.45 Å plain / 1.33 Å permutation-invariant.

## Rules added

1. **A minimum claim requires `n_negative = 0`**, by the same standard that a TS claim requires 1.
   Intermediates that anchor a mechanism are load-bearing and must be certified like saddles.
2. **A converged force is not a stationary point** on soft systems. `fmax < tol` at 0.006 and at the
   valley floor are the same number here. When a species carries a conclusion, take the Hessian.
3. **Connectivity gates must be evaluated on relaxed geometries.** A hard distance threshold applied
   to an unconverged landing is a coin flip; this one landed 0.01 Å on the wrong side.
4. **Relaxed-scan chaining is what makes a scan a path.** Relaxing points independently would
   destroy the continuity that lets the maximum bound a barrier. Tighten the tolerance, never the
   chaining.
5. **The "did it stay?" test belongs on the reaction-coordinate fingerprint, not on a Cartesian
   norm.** `‖x_relaxed − x‖ < 0.30 Å` is inflated by free outer methyl rotors, which say nothing
   about whether the species survived; it labelled reaction 5's zero a non-minimum on a 0.338 Å move
   that left every reacting distance within 0.03 Å. Measure the displacement where the claim lives.
6. **Prefer a reference that does not depend on locating a floppy basin.** Reaction 6's reactant side
   holds three basins inside 0.044 eV, so a complex-referenced barrier carries an irreducible
   ambiguity at that scale. Quote bimolecular barriers against separated reactants, which is unique,
   and give the complex-referenced value as the secondary number.
7. **Anything a published number divides by must be stored like the number itself.** Reaction 4's
   zero was never saved, so its barrier cannot be reproduced or corrected — only rebuilt. Endpoints
   are deliverables, not intermediates.

## It was not reaction 6's problem — reaction 5 fell the same way

Once rule 1 existed, it had to be applied to the other three vendor intermediates, none of which had
ever had a Hessian either. Reaction 5's pentacoordinate silicate — the "genuine chemical species" the
whole process recommendation was built on — was tested first:

| test | result |
|---|---|
| analytic Hessian at +1.065 eV | **`n_negative = 2`** (softest −0.00405, −0.00130; fmax 0.00825) |
| free relaxation, `fmax_tol = 0.0015` | **−0.079 eV**, fmax 0.00147, converged, 231 iterations; moved **5.375 Å**, released **1.144 eV**; O9–Si6 **1.866 → 3.874** |

The relaxed fingerprint `[O9–H14, C1–Si6, O9–Si6, C1–H14] = [0.963, 1.883, 3.874, 3.567]` is the
**reactant complex** (reference `[0.963, 1.876, 3.830, 4.117]`; only the long floppy C1–H14 differs).
So reaction 5's saddle descends to the reactant complex forward and the product in reverse:
**concerted, exactly as `2026-07-22-rxn5-ring-opening-ts.md` originally claimed** before a
`fmax_tol=0.01` landing was mistaken for a species and the document was "corrected" to stepwise.

Two consequences beyond the mechanism: the "TS1 not yet found, so +1.208 eV is only a lower bound"
caveat is **void rather than open** — no intermediate, no TS1 — and reaction 5's zero is uncertain by
≤0.08 eV, the same way reaction 6's is.

## Reaction 7 makes it three for three

> **Withdrawn for the mechanism on 2026-12-31.** The structure below is no minimum, but there is one
> close by. See the correction at the top.

Reaction 7's is the worst provenance of the four: `.scratch/rxn7v/finish.py:66` prints neither `fmax`
nor `converged` **and discards the geometry**, so the landing had to be regenerated from the certified
TS (analytic Hessian, `n_neg = 1`, mode −0.21315 against finish.py's FD −0.193; the intermediate side
identified by geometry — C1–Si10 2.474 → 2.287 along +v, → 2.662 along −v).

Regenerating it at `fmax_tol = 0.006` already corrects the published number:

```
E = +0.777 eV   (finish.py published +0.948 at fmax_tol = 0.01)   fmax 0.00513, converged, 58 it
    O13–H18 0.962   C1–Si10 1.917   O13–Si10 2.087   C1–H18 2.202
```

**+0.948 → +0.777, overstated by 0.171 eV** — the second published energy this defect corrupted,
after reaction 6's contact pair (+0.230 → +0.030). The relaxation direction is the
same signature seen twice already: the O–Si contact lengthens (1.907 → 2.087) while the ring C–Si
bond contracts back (1.984 → 1.917) — it is retreating toward the reactants.

The analytic Hessian at that landing: **`n_negative = 2`** (softest −0.00326, −0.00131; fmax 0.00513)
— the same index and the same magnitudes as reaction 5's. And the behavioural test agrees, as it has
every time:

```
free relaxation, fmax_tol = 0.0015 →  E = −0.064 eV   fmax 0.00150  converged  100 iterations
                                      moved 3.324 Å, released 0.841 eV
                                      O13–Si10 2.087 → 3.392 (broken); C1–Si10 1.917 → 1.860 (ring bond restored)
```

Reaction 7 is concerted, and its reverse side lands 0.064 eV below the published zero.

## Final score: four intermediates, four are not minima

| intermediate | `n_negative` | slide | released | lands at |
|---|---|---|---|---|
| rxn 6, O–Si adduct (+0.846) | **1** | 3.591 Å | 1.012 eV | −0.181 eV, reactant side |
| rxn 5, pentacoordinate Si (+1.065) | **2** | 5.375 Å | 1.144 eV | −0.079 eV, the reactant complex |
| rxn 7, pentacoordinate Si (+0.777) | **2** | 3.324 Å | 0.841 eV | −0.064 eV, reactant side |
| rxn 4, contact pair (+0.405) | **3** | 2.189 Å | 0.522 eV | **−0.117 eV, below its own zero** |

Reaction 4's is the worst index of the set — softest modes −0.00412, −0.00226, −0.00203 (fmax
0.00825), from the same regime as the rest (`.scratch/irc_rxn4.log`: `forward: fmax->0.0083 (CONV)`).
Its tight relaxation (82 iterations to `fmax = 0.00140`) breaks the contact apart — O5–Si6
2.464 → 3.472, H24–C10 2.577 → 3.314, both original bonds untouched (O5–H24 0.962, Si6–C10 1.849) —
and lands **0.117 eV *below* the reactant complex that defines reaction 4's zero**. So reaction 4
carries both errors at once: a phantom intermediate *and* a zero that is too high, which understates
its barrier. If that landing certifies as a minimum, rxn 4's audited **+1.545 eV becomes ≈ +1.662 eV**.

**Every intermediate in the vendor benchmark fails.** Not one had ever been given a Hessian.

Note the third column against the second: the spectral test needs an eigenvalue and the behavioural
test needs a kilosecond of relaxation, and they were designed so that a real species would separate
them. Nothing separated them. Every landing sat 0.8–1.1 eV above a floor it reached in 100–231 FIRE
iterations once the tolerance stopped hiding it.

## The zeros were never certified either

Worth separating from the above, because the error runs the **opposite way**. Every barrier here is
`E(TS) − E(reactant complex)`, and no reactant complex has ever had a Hessian: neither
`2026-07-20-bimolecular-endpoint-construction.md` nor any of the three endpoint scripts calls
`classify_stationary_point`. The zeros are geometries relaxed to `fmax_tol = 0.005` and adopted.

All three stored zeros have now been tested, and a deeper reactant-side structure — since
**certified** — has surfaced beneath all four reactions:

| reaction | published zero `n_neg` | relaxed to | deepest **certified** basin |
|---|---|---|---|
| rxn 4 | *geometry lost — cannot be tested* | — | −0.576 eV (2 descent steps) |
| rxn 5 | **0** | −0.038 eV (moved 0.338 Å) | −0.079 eV |
| rxn 6 | **1** | −0.192 eV (moved 1.307 Å) | −0.225 eV (three basins within 0.044 eV) |
| rxn 7 | **1** | −0.212 eV (moved 1.494 Å) | −0.212 eV |

**A zero that is too high understates its barrier**, so this compounds with the intermediate errors
rather than cancelling them. Each published vendor barrier was a lower bound by exactly its reactant
binding energy; certified, the complex-referenced barriers are +0.08 to +0.21 eV above the published
values (full table below).

Two of the four rows deserve reading carefully rather than by their verdict strings.

**Reaction 5's zero is essentially right.** `n_neg = 0` passed, and the relaxation moved 0.338 Å for
0.038 eV with the reaction-coordinate fingerprint barely changing (O9–Si6 3.830 → 3.802). The script
labelled it "NOT a certified minimum" because my own `stayed` criterion is `moved < 0.30 Å`, a
threshold calibrated against slides of 2–5 Å. Intra-basin relaxation of a floppy 27-atom complex is
not the same phenomenon, and the label overstates the finding — recorded here as the data, not as the
label. (The criterion itself is wrong and is fixed in the rules below: the displacement test belongs
on the reaction-coordinate fingerprint, not on a Cartesian norm that outer methyl rotors inflate.)

**Reaction 6's reactant side is a manifold, not a structure.** Three basins are now known within
0.044 eV of each other — −0.192, −0.181 and −0.225 eV — differing mainly in how the two fragments sit
against one another (H27–Cl17 4.384 vs 2.454 vs 2.464 Å), and **all three are certified `n_neg = 0`**.
That is the real lesson about zeros, and it is not "the relaxations were sloppy": three genuine minima
inside 0.044 eV means **the reactant complex of two large molecules is a floppy manifold of
near-degenerate van der Waals basins, so a complex-referenced barrier is not uniquely defined at the
0.05 eV level.** It depends on which basin the endpoint construction happened to land in. Reactions 4
and 7 sharpen the point: their reactant sides are so flat that the first, second and even third
relaxation still returned `n_neg = 1`, and reaching a certified basin needed explicit steps along the
softest negative mode. Every zero error in this table is a symptom of that flatness.

### Both references, all four reactions, certified

`.scratch/zero_close.py` closed both. For the **complex** reference it collected every reactant-side
geometry now known per reaction and certified each to the deepest `n_neg = 0` basin. For the
**separated** reference — `E(TS) − E(monomer₁) − E(monomer₂)`, which depends on no complex basin at
all — it certified the four monomers (all `n_neg = 0`; silanol, the 4-ring, the 6-ring, and the
acyclic disilane) and took the barrier straight from each audited TS's stored absolute energy.

| reaction | published | certified deepest basin (abs. E, Ha) | **vs complex** | **vs separated** |
|---|---|---|---|---|
| rxn 4 | +1.545 | −3865.418550 | **+1.716** | **+1.405** |
| rxn 5 | +1.005 | −2984.178077 | **+1.084** | **+0.789** |
| rxn 6 | +0.892 | −4233.680248 | **+1.117** | **+0.735** |
| rxn 7 | +1.291 | −4233.676307 | **+1.503** | **+1.229** |

Both columns are computed the same way, from absolute energies: `vs complex = E(TS) − E(basin)`,
`vs separated = E(TS) − E(monomer₁) − E(monomer₂)`. Reaction 4's complex column is **not** blank —
an earlier draft called it unreportable because its *published* zero geometry is lost, but the
certified basin carries its own absolute energy (−3865.418550 Ha, a reactant-side minimum: O5–H24 and
Si6–C10 intact, no new bonds, bound 0.311 eV below separated reactants), so the barrier follows
directly without ever touching the lost zero. It lands at +1.716 eV — 0.171 eV above the audited
+1.545, exactly the amount by which this basin is deeper than the lost reactant complex the audit used.

Two internal checks confirm the rest. Each complex-referenced barrier exceeds the published one by
that reaction's reactant binding energy (0.079, 0.225, 0.212 eV for 5/6/7) — the "lower bound"
flagged earlier, now firm. And `vs complex − vs separated` equals each basin's binding energy below
separated reactants (0.311, 0.295, 0.382, 0.274 eV), so the two references differ by exactly a
certified, per-reaction quantity. The separated barriers cost no new SCF — all four TS files store an
absolute energy, so each is one subtraction — and are deliberately **not** computed as
`barrier + E(zero) − E(sep)`, which would smuggle the once-uncertified complex back into the one
number whose point is not to depend on it.

*(The monomers are the lowest conformers, not merely certified minima: `.scratch/mono_conf.py`
enumerated the ETKDG ensemble of each and DFT-relaxed it — silanol 1, 4-ring 3, 6-ring 8-of-20,
acyclic 8-of-16 conformers, the ring/acyclic caps logged as bounded coverage. The lowest sat
0.0000–0.0017 eV below the geometry originally stored, and each within-monomer spread was ≤0.0006 eV.
Those few-meV drops are already folded into the separated barriers above; they raise each by
0.002–0.003 eV over the incumbent-monomer values, which is why the reference is called
conformer-insensitive rather than merely conformer-checked. The one soft spot, stated: ETKDG prunes on
heavy-atom RMS, so pure rotor states — the Si–O–H dihedral, methyl spins — are never generated as
distinct conformers, and the silanol returned a single conformer at every threshold. Rotor barriers
here are ~10 meV; the same silanol enters all four reactions, so a rotor error shifts all four
references identically and cancels from every comparison between them, though not from an absolute
number.)*

One argument for it is reproducibility. Reaction 4's *published* reactant complex is unrecoverable,
but its separated reactants are two molecules named in a committed file
(`data/vendor_reactions/vendor_reactions.json`, `4ef67a8`) and were rebuilt from the mapped SMILES.
The certified reactant basin found here gives reaction 4 a complex-referenced barrier too (+1.716 eV),
but only because a *new* basin was located and certified — the original number still cannot be
reproduced, only replaced. The separated reference needs no such luck: it is rebuildable from the
committed inputs for every reaction, by construction.

The decisive argument is that **the published report already uses the separated reference — for half
its numbers.** Checking the stored energies against the published reaction energies:

| reaction | ΔE vs complexes | ΔE vs separated | published |
|---|---|---|---|
| rxn 5 | −2.315 | **−2.541** | −2.54 |
| rxn 6 | −0.282 | **−0.391** | −0.39 |

The published reaction energies are separated-referenced; the published barriers are
complex-referenced. **The thermodynamic and kinetic numbers for the same reaction sit on different
zeros**, and nothing in the reports says so. Anyone drawing an energy diagram from them places the TS
too low relative to the product by exactly the reactant binding energy — 0.226 eV (rxn 5), 0.170
(rxn 6), 0.076 (rxn 7). Moving the barriers onto the separated reference does not impose a new
convention; it makes the report internally consistent for the first time.

Two measurements support the choice quantitatively rather than by argument. Relaxing at
`fmax_tol = 0.0015`, the **monomers** move 0.013–0.068 Å for 0.002–0.007 eV, while the **complexes**
move 1.307–1.494 Å for 0.192–0.212 eV — two orders of magnitude apart. And the softest vibrational
eigenvalue of a certified monomer is ~2.7×10⁻³ against ~1×10⁻⁴ for the complexes. The reference built
on stiff objects is the stable one; that is not a preference, it is the reason the other one drifted.

Changing which reference the vendor report leads with is an outward-facing decision, so both are
being computed (`.scratch/zero_close.py`) and neither is being adopted unilaterally.

Reaction 4's published zero is worse than uncertified: **its geometry does not exist on disk at all.** Only
reactions 5, 6 and 7 have an `endpoints.npz`; `docs/results/data/` holds four rxn 4 *saddles* and no
endpoint; all that survives of reaction 4's zero is a four-number fingerprint hard-coded in
`.scratch/irc_check.py:34` (`reactant=[0.961, 1.856, 3.797, 3.654]`). The denominator of the vendor's
largest barrier is not reproducible without rebuilding it. That it went unnoticed for eleven days is
the same defect as the rest of this document in a different guise: **nothing ever asked the zero for
anything**, so nothing noticed it had not been kept.

Reaction 4's *deeper* complex does exist as a saved geometry — the −0.117 eV landing above, whose
fingerprint `[0.962, 1.849, 3.472, 3.314]` is the same complex pulled tighter (O5–Si6 3.797 → 3.472).
If it certifies at `n_neg = 0` it becomes the zero, and the lost geometry stops mattering.

**What this costs the vendor report.** Headline finding 1 — "none of these reactions is the concerted
four-centre metathesis the atom mappings suggest; the process lever is intermediate stability" — is
retracted for all four reactions. The saddles survive (they were certified throughout); the
*mechanism* did not, and the *numbers* move by the zero corrections above. That asymmetry is the
point: saddles had a rule and intermediates did not, so the half of every barrier nobody had written
a rule for is the half that was wrong.

## Why plausibility was the trap

Pentacoordinate silicon is real, well-documented chemistry, and finding it in a silicon reaction is
what one expects. That is precisely why the claim went eighteen days without anyone — including the
author of the rule that would have caught it — asking for its Hessian. The certification rule existed
and was enforced for saddles because a saddle is *defined* spectrally, so there was no way to state
one without the eigenvalue count. A minimum is equally defined spectrally, but "it relaxed and
converged" reads like a proof and is not one.

The correction ran in the opposite direction too: reaction 5's *original* concerted claim was correct
and was overturned by the uncertified intermediate. So the defect did not bias toward one answer — it
substituted an unmeasured claim for a measured one, twice, in both directions.

## Cost

~11 GPU-hours for reaction 6: outward drive 12 887 s, inward drive 8 721 s, s4 IRC 2 069 s,
certification 2 837 s, plus the excluded path methods. Reaction 5's certification: 2 464 s (Hessian
152 s + relaxation 2 312 s). The analytic Hessian (M25) is what made this affordable — 360 s per
33-atom Hessian against ~54 min by finite difference; at the old cost neither the two-geometry
cross-check that settled reaction 6 nor the sweep across the other reactions would have been run.
