# Verified TS #4 — vendor reaction 5, ring-opening (27 atoms)

**Run date:** 2026-07-21/22 · **Level:** B3LYP-D3/def2-TZVP/RI on GPU (vendor-specified) · **System:**
vendor reaction 5, (CH₃)₃Si–OH + 1,3-disilacyclobutane (Cl₂Si–CH₂)₂ → ring-opened siloxane adduct
(27 atoms, vendor mapping)

> ## ⚠️ THE 2026-07-22 CORRECTION BELOW IS RETRACTED (2026-07-31) — the mechanism is CONCERTED
>
> **The original claim in this document was right, and the correction that overrode it was wrong.**
>
> The pentacoordinate intermediate the correction rests on has now been given the Hessian it never
> got, and the relaxation it never got:
>
> | test | result |
> |---|---|
> | analytic Hessian (M25) at +1.065 eV | **`n_negative = 2`** — softest modes −0.00405, −0.00130 (fmax 0.00825). A minimum has zero. |
> | free relaxation, `fmax_tol = 0.0015` | **E = −0.079 eV**, fmax 0.00147, converged, 231 iterations. Moved **5.375 Å**, released **1.144 eV**. O9–Si6 **1.866 → 3.874**; C1–Si6 2.098 → 1.883. |
>
> The relaxed fingerprint `[O9–H14, C1–Si6, O9–Si6, C1–H14] = [0.963, 1.883, 3.874, 3.567]` is the
> **reactant complex** (reference `[0.963, 1.876, 3.830, 4.117]`; only the long, floppy C1–H14 differs,
> a conformer distinction) — and 0.079 eV below the published zero. So this saddle's forward side
> descends to the reactant complex and its reverse side to the product: **it connects the endpoints
> directly.** Concerted four-centre σ-bond metathesis, as first published.
>
> **Three consequences:**
> 1. The stepwise profile in the correction below — reactant → [TS1] → intermediate → this TS →
>    product — has no intermediate in it, and therefore no TS1. **The "TS1 not yet found" caveat is
>    void, not open.** The "barrierless step 1 ending at the intermediate" was a monotone climb toward
>    this saddle, exactly as two restrained drives later showed for reaction 6.
> 2. **+1.208 eV is not a lower bound**, it is the barrier — superseded only by the 2026-07-28
>    conformer audit's lower-conformer value of **+1.005 eV**.
> 3. The reactant-side zero is uncertain by ≤0.08 eV (this relaxation found something deeper);
>    certification pending, so the zero has not been moved.
>
> **Why it went wrong:** the landing was accepted because `fire_minimize` reported it converged at
> `fmax_tol = 0.01`. On a 27-atom system with soft torsions that criterion is met far above the floor
> of a long shallow valley. Reaction 6's equivalent species converged at fmax 0.0057 and still slid
> 3.59 Å, releasing 1.012 eV. Both failed the same way, one week apart, for the same reason. See
> `2026-07-31-uncertified-intermediates-four-mechanisms-retracted.md`.
>
> **Worth stating plainly:** a chemically plausible story (pentacoordinate silicon is real chemistry)
> displaced a correct measured claim, and stood for nine days, because the geometry supporting it was
> never certified. Plausibility is what made it hard to doubt.
>
> ## ⚠️ CORRECTED 2026-07-22 — the mechanism is STEPWISE, not concerted *(RETRACTED — see above)*
>
> A connectivity check (IRC-style displacement along the reaction mode, run after this document was
> first published) showed that **this saddle does not connect the reactant complex to the product.**
> Descending the reaction mode gives:
>
> - **reverse → the product** (O9–Si6 1.610, C1–H14 1.090 — connectivity correct) ✓
> - **forward → a PENTACOORDINATE SILICON INTERMEDIATE**, not the reactant complex:
>   O9–Si6 = **1.866 Å (already bonded**, vs 3.830 in the reactant), ring C1–Si6 = 2.098 (stretched,
>   not broken), O9–H14 = 0.980 (H still on oxygen). Si6 carries five bonds — O9, C1, two Cl and a
>   ring carbon.
>
> So the reaction proceeds **reactant complex → [TS1, NOT YET FOUND] → pentacoordinate intermediate
> → this TS → product**, and the energy profile is:
>
> | species | E rel. reactant complex |
> |---|---|
> | reactant complex | 0.000 eV |
> | pentacoordinate intermediate | **+1.065 eV** |
> | **this TS** | **+1.208 eV** |
> | product | −2.315 eV |
>
> **What still stands:** this geometry is a genuine, certified first-order saddle (`n_negative = 1`,
> stable across four step sizes) and it is the TS of the elementary step *intermediate → product*.
>
> **What was wrong below:** calling the mechanism a concerted four-center σ-bond metathesis, and
> presenting +1.208 eV as *the* barrier for the reaction. The elementary step this saddle governs has
> a barrier of only **+0.143 eV** above the intermediate — nearly free — which strongly implies the
> **rate-determining step is the first one, whose TS has not been located.** TS1 lies at or above
> +1.065 eV; if it exceeds +1.208 eV, the true overall barrier is higher than the number reported
> here. Until TS1 is found, +1.208 eV should be read as *a lower bound* on the overall barrier, not
> the barrier.
>
> The comparison with reaction 4 further down (and reaction 4's own +2.02 eV) is therefore also
> provisional: **reaction 4 has not yet been connectivity-checked** and may well have the same
> stepwise character, since it is the same four-center pattern on silicon.

> **The original claim (as first published).** A four-center σ-bond-metathesis TS that opens a
> strained four-membered ring, certified `n_negative = 1` and stable across four finite-difference
> step sizes. Second of the 8-reaction vendor benchmark; introduces the second vendor mechanism
> (ring-opening, vs reaction 4's acyclic metathesis) and the first bimolecular→**unimolecular**
> topology.

## The verified saddle

| quantity | value |
|---|---|
| reaction mode | **−0.1464** (spread 3e-5 across h = 0.005 … 0.04) |
| n_negative | **1**, identical at every step size |
| fmax | 0.0041 |
| forward barrier (vs reactant complex) | **+1.208 eV** |
| reverse barrier (vs product) | **+3.524 eV** |
| consistency | 1.208 − 3.524 = −2.316 eV = the independently computed complex→product energy (−2.32) |

Geometry — all four bonds partial:

| bond | reactant | **TS** | product | role |
|---|---|---|---|---|
| C1–Si6 | 1.876 | **2.323** | 4.794 | ring bond, breaks |
| O9–H14 | 0.963 | **1.048** | 5.908 | silanol O–H, breaks |
| O9–Si6 | 3.830 | **1.798** | 1.603 | siloxane, forms |
| C1–H14 | 4.117 | **1.679** | 1.088 | C–H, forms |

Endpoints (fragment assembly for the reactant complex, single relaxed molecule for the product):
binding −0.226 eV, product ring confirmed open (C1–Si6 4.794 Å), reaction energy −2.54 eV from
separated fragments.

## A prediction that held — and the intermediate result that looked like it hadn't

Before running anything energetic, the ring-strain argument predicted reaction 5's barrier should be
**lower** than reaction 4's +2.02 eV: a strained four-membered ring is destabilised, so opening it
releases that strain. The reaction energy supported it immediately (−2.54 eV vs reaction 4's −1.36).

The first drive then produced a top of **+3.26 eV** — apparently refuting the prediction, and it was
reported as such at the time. That number turned out to be an artefact of the drive coordinate (§
below). With the corrected coordinate the barrier is **+1.208 eV**, 0.81 eV below reaction 4, and the
prediction holds.

Worth recording because the sequence is the interesting part: an *a priori* physical prediction, an
intermediate measurement that appeared to refute it, and a methodological bug that turned out to be
the reason. The intermediate number was reported honestly as a miss rather than explained away —
which is what made it worth re-examining the coordinate rather than the prediction.

## The methodology finding: I mis-generalised reaction 4's lesson

Reaction 4's write-up recorded the rule "drive every bond the mapping says changes — breaking as well
as forming." Applying that here — restraining the breaking **ring** bond C1–Si6 on a schedule
alongside the two forming bonds — actively caused the failure:

| | drive v1 (ring bond driven) | drive v2 (forming bonds only, ring free) |
|---|---|---|
| barrier top | +3.26 eV | **+1.79 eV** |
| O9–H14 at the top | 0.965 (**untouched**) | **1.179** (stretched 22%) |
| ring C1–Si6 along the path | forced open on schedule | 1.876 → 1.891 → 1.936 → 2.085 (breaks in response) |
| refinement outcome | ran **backwards** to an index-2 saddle, silanol drifted away (O9–Si6 2.72 → 3.16) | converged to the verified TS |

Forcing the ring open as an independent coordinate let it open **before the silanol engaged**. A
strained four-ring opening on its own is expensive, so most of that +3.26 eV was the cost of a
process that does not happen — and releasing the restraints let the structure slide back.

**The correct generalisation is not "drive the breaking bonds."** It is:

> **Choose a drive coordinate that no non-reactive shortcut can satisfy.**

- Reaction 4's shortcut was *compressing two separate molecules together* without reacting — there,
  adding a breaking bond removed it.
- Reaction 5's shortcut was *opening the ring without the attacking fragment* — there, adding the
  breaking ring bond **created** it, and the fix was to drive only the two forming bonds, both of
  which require the silanol to actually engage.

The rule as originally written was a correct fix for one case over-generalised into a principle. The
diagnostic that catches either failure is the same and costs nothing: **at a genuine four-center TS
guess, all four mapped bonds are intermediate.** Drive v1's top had a breaking bond at its
equilibrium length, which was visible in the output before any refinement was run.

## Tooling notes (both honest)

- **M21 (Bofill Hessian updates) barely helped here:** 9 refinement steps needed **7** exact
  Hessians, versus reaction 4's 4 steps / 1 Hessian. The guards fired repeatedly, meaning this
  surface is anharmonic enough that quadratic extrapolation from a gradient difference does not hold
  over a trust-radius step. M21 is not broken — it degrades honestly and reports it via
  `exact_hessians` — but its benefit is system-dependent and should not be assumed.
- **M23 (concurrent Hessians via CUDA MPS) paid for itself on this reaction alone:** 12 Hessians
  (7 in refinement + 1 certification + 4 in the h-sweep) at ~19 min instead of ~41 — about 4.4 h
  saved, more than the development cost.

## Scope

Pure DFT. The reaction-specific input was the drive-coordinate choice, corrected once. What carries
to reactions 6–8 is the process (fragment-assembly endpoints with a binding check, a drive coordinate
chosen against shortcuts, all-four-bonds-partial as a pre-refinement check, h-sweep on any soft mode)
— not a learned surface. The ML family-transfer premise remains untested.

---

## Postscript — how the error survived four checks, and what caught it

Everything the pipeline verified was true. What it never checked was the thing that mattered most.

| check we ran | what it actually proves |
|---|---|
| `n_negative = 1` | it IS a first-order saddle — **but of which elementary step, unspecified** |
| stable across 4 FD step sizes | the mode count is not a numerical artefact |
| all four mapped bonds intermediate | the geometry lies between the endpoints — **not that a path reaches them** |
| forward − reverse barrier = reaction energy | the saddle is energetically between the endpoints. **This identity holds for ANY saddle evaluated against any two endpoints; it carries no connectivity information at all.** It was the most reassuring-looking number and the emptiest. |

The check that found it — displace along the reaction mode, minimise, look at where you land — is
standard practice (IRC) and should have been in the pipeline from the first verified TS. It was not.
It cost ~45 min per reaction; the claim it corrected had already been committed and pushed.

**A second, self-inflicted near-miss.** The connectivity script's classifier picked whichever endpoint
was *closer* and reported that as the match. The forward direction landed **53% off** the reactant
fingerprint and it printed `matches REACTANT`, then `VERDICT: CONNECTED`. Only reading the raw
distances — `O9–Si6 = 1.866` where the reactant has 3.830 — exposed it. A test that must always
choose between two labels cannot report "neither", which is exactly the answer here. Fixed to require
the match to be good (>25% relative deviation → `neither`).

**Rules added:**
- **Every TS claim requires a connectivity check.** `n_negative = 1` identifies a saddle; only IRC
  identifies *which reaction* it is the saddle of.
- Never report "forward − reverse = ΔE" as evidence of anything but arithmetic consistency.
- A classifier that can only return one of N labels must also be able to return *none of them*.
- On silicon, expect pentacoordinate intermediates: an apparently concerted four-center attack at Si
  is a stepwise addition–elimination until an IRC says otherwise.

---

## FINAL RESOLUTION (2026-07-23): TS2 is rate-determining; +1.208 eV stands

Two independent methods agree that **step 1 (reactant complex → pentacoordinate intermediate) has no
resolvable barrier of its own**:

1. **Two-coordinate relaxed drive** (O9–Si6 AND C1–H14 driven — the corrected version after the
   single-coordinate attempt wandered 0.5 eV off): monotonic climb ending at the intermediate's
   fingerprint to within 0.06 eV. No interior maximum.
2. **CI-NEB** (9 images, seeded from the drive's relaxed points after the linear band failed the
   min-distance safety check at 0.792 Å): the climbing image converged onto the intermediate itself
   (ΔE 0.006 eV, fingerprint identical) — no missed saddle anywhere on the path.

Final profile: reactant complex 0.000 → (monotonic ascent) → pentacoordinate intermediate +1.065 →
**TS2 +1.208 (rate-determining)** → product −2.315 eV. The published barrier needs no revision; the
mechanism correction (stepwise via pentacoordinate Si) from the 2026-07-22 note stands.

Cost postscript: the NEB confirmation took 4209 SCF solves / 12.3 h (unconverged — nothing to climb
to on a barrierless segment) vs the drive's ~700 / 2.5 h. NEB earned its keep as an *arbiter* (it is
coordinate-free, so it cross-checks the drive's coordinate choice), not as the primary search tool.
