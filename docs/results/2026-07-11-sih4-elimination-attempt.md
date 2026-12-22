# SiH₄ → SiH₂ + H₂ — first Si reaction through the pipeline (honest partial)

**Run date:** 2026-07-11 · **Method:** full pipeline (endpoint relaxation → linear-path dataset →
train hs=16 → CI-NEB on MLPES → one active-learning round → Hessian classifier) · **Labels:**
pbe/sto-3g/RI · **System:** SiH₄ → SiH₂ + H₂ (1,1-elimination; smallest member of the
silane/chlorosilane family proposed to the vendor)

> **Scope — read first.** Honest partial: the pipeline **mechanics** all worked (including the new
> active-learning loop), the linear path needed **no hand-designed reaction coordinate** (unlike
> HCN), and the stationary-point classifier **caught a false positive in the wild** — but **no
> verified TS was found**. The blockers are two real findings about this reaction class, not
> pipeline bugs.

## What worked

- **Si end-to-end:** SiH₄ relaxed (fmax 0.019, classifier: clean minimum, 0 negative modes);
  SiH₂ + H₂ composite relaxed (fmax 0.006). L2 covers Si; SCF/gradient/minimizer all fine.
- **No hand prior needed for the path:** linear interpolation is physical here (max path fmax 0.275
  vs HCN's 66.8) — the leaving H₂ crosses no atoms. The arc coordinate was an HCN-specific need,
  not a universal one.
- **Learning works:** held-out force-MSE 5.8e-4 (95.3% of variance) on the linear-path region.
- **The classifier caught a false positive.** The round-2 cineb TS candidate had DFT fmax 0.016 and
  sat above both endpoints — it **passes every pre-M16 criterion**. The Hessian classifier showed 3
  small negative modes (−0.065, −0.015, −0.011) and no strong one: it is a point on the flat
  dissociation tail (Si–H 2.89, H–H 0.739 = free H₂), **not** a saddle. Without M16 this would have
  been declared a success. The verdict is honestly **False**.

## The two real findings (why this reaction is hard)

1. **Late TS with a near-barrierless reverse.** Found "barrier" +4.00 eV vs reaction energy +3.91 eV
   → the saddle sits ≈0.09 eV above products. This matches known chemistry (SiH₂ + H₂ insertion is
   nearly barrierless). The energy profile is almost monotonically uphill with a tiny hump at the
   end — the hardest shape for CI-NEB: the climbing image wanders on the plateau (cineb fmax 0.10 →
   0.18, never converged; the highest image landed on the tail). HCN's symmetric ~3 eV hump was the
   easy case.
2. **The TS region is SCF-hostile at this level of theory.** The active-learning round tried to
   label the band cineb visited: **8/18 geometries failed SCF** (robustness ladder exhausted), all
   in the compressed three-center region. **The model cannot learn a region we cannot label** — the
   active-learning loop breaks at the labeling step, which is a DFT-layer limitation (pbe/sto-3g +
   current ladder), not an ML one.

## Consequences

- **For the vendor direction (gas-phase Si):** the DFT layer needs hardening for Si three-center
  regions before any silane/chlorosilane TS work is deliverable — larger basis (often *better*
  SCF-behaved than sto-3g), level shifting / better initial guesses in the ladder. Known cost: the
  energetics at sto-3g are already off by ~1.4 eV on the reaction energy (3.91 vs ~2.5 exp), so a
  bigger basis is needed for *numbers* anyway, independent of convergence.
- **For the TS-search machinery:** late-TS/flat-plateau saddles need either a climbing strategy
  robust to plateaus (e.g. energy-weighted image distribution, or searching from the product side
  where the barrier is 0.09 eV) or a Hessian-based refiner that walks uphill along the lowest mode
  from a nearby guess. Deferred, now with a concrete grounded test case.
- **Methodology:** "fmax small + above both endpoints" is **demonstrated insufficient** as a TS
  criterion — it just produced a live false positive. The classifier gate is now mandatory for any
  TS claim in this project.

## Numbers

| item | value |
|---|---|
| SiH₄ minimum | fmax 0.019, 0 neg modes (verified) |
| SiH₂+H₂ endpoint | fmax 0.006; **4 small neg modes** (soft inter-fragment modes — dissociated endpoints are not cleanly classifiable; NEB only needs a basin representative) |
| reaction energy | +3.91 eV (exp ~2.5 — sto-3g artifact) |
| linear-path top | +7.91 eV (bad path, as expected; forces physical throughout) |
| held-out force-MSE (r1) | 5.8e-4 (95.3% of variance) |
| cineb | not converged either round (0.101 → 0.181) |
| TS candidate | Si–H 2.89 / H–H 0.739; DFT fmax 0.016; **3 neg modes → NOT a saddle** |
| cost | 167 SCFs total (stage 1: 108, stage 2: 99, incl. 2 classifier Hessians) |

**Bottom line:** pipeline mechanics validated on a new element and a new reaction type; no TS claim
made — the classifier prevented a false one. Next steps are concrete: harden the DFT layer for the
three-center region (needed for the vendor's Si scope regardless), and add a plateau-robust saddle
strategy for late-TS reactions.

---

## Addendum (2026-07-18): attempt 2, with the hardened DFT layer

Re-ran with def2-svp labels + the soscf ladder rung (M17), barrier-region densification, and two
active-learning rounds. **Still no verified TS — but the failure moved, and the hardening delivered
everything it promised:**

- **0/101 SCF failures** (was 8/18): M17 fully removed the labeling blocker, in production.
- Reaction energy **+2.82 eV** (was +3.91; exp ~2.5). Endpoints relaxed clean at def2-svp.
- **The AL loop genuinely converges the band:** cineb fmax 0.73 → 0.156 → 0.0376 across rounds.
- The TS candidate now has the **right shape** (three-center: Si–H 1.96, H–H 0.89 — vs attempt 1's
  fully-departed H₂ at 2.9 Å).
- But the classifier verdicts it honestly: fmax 0.0885 (not stationary), **n_neg = 2** (−0.963
  reaction mode + a −0.161 second mode) — an off-ridge high point, not the saddle; its +4.93 eV
  "barrier" overshoots the expected ~3 eV, so the band still cuts a ridge.

**Revised diagnosis — the wall is (probably) label quality, not search.** The candidate sits at
essentially the grounded near-degenerate geometry (H₂ ~0.85–0.89 Å at ~2.0 Å from Si, fractional
occupation 1.72): **this reaction's TS lives inside the strong-correlation region**, where the RKS
label itself is questionable (soscf makes it *converge*, not *right*) and the L3=0 assumption
breaks. Unlike HCN, whose TS sits in clean closed-shell territory. Secondary engineering issue:
each AL round retrains from scratch with a fixed epoch budget on a growing set (round-2/3 fits
degraded) — warm-starting or scaling epochs would help.

**Honest options from here:** (a) accept that SiH₄'s TS needs beyond-RKS labels (or at least
L3-informed ones) — a label-quality milestone, not a search one; (b) test the pipeline's search
machinery on a family member whose TS is *not* strongly correlated (e.g. a chlorosilane), keeping
SiH₄ as the hard benchmark; (c) both. Recorded, not yet chosen.
