# First real-molecule TS attempt — CI-NEB on HCN⇌HNC over a DFT surface

**Run date:** 2026-07-10 · **Method:** CI-NEB (`atomistic_foundation/saddle`) on `CachedDFTPES` ·
**Level:** pbe/sto-3g/RI (cpu) · **System:** HCN → HNC hydrogen migration (closed-shell singlet)

> **Scope — read first.** This is the **first end-to-end run of the saddle-search pipeline on a real
> molecule**: the analytic-validated climbing-image NEB driving a real DFT energy+gradient surface.
> It is an honest **partial result** — the run did **NOT** reach a converged transition state. It is
> reported as-is because it quantifies *where the DFT-in-the-loop approach stands and why it is
> impractical*, which is the motivation for the next milestone. Nothing here is a production TS.

---

## Headline

**The pipeline runs end-to-end and produces a chemically sensible bent saddle estimate, but does NOT
converge to a real transition state — and the raw-DFT cost makes reaching one impractical.**

- **Machinery works:** CI-NEB drove a real DFT surface without breaking; the band stayed **bent**
  (no collinear coalescence), and the saddle estimate has the correct HCN⇌HNC topology — H bridging
  C and N (C–H ≈ 1.40 Å, N–H ≈ 1.41 Å, C–N ≈ 1.27 Å).
- **Did NOT converge:** final `fmax = 0.166 Ha/Å` after **200 iterations** — well above the run's
  `fmax_tol = 0.05`, and that target is itself **~30–100× too loose** for a molecular TS (a real
  criterion is ≈ 0.001–0.002 Ha/Å ≈ 0.03–0.05 eV/Å). The tail is slow: fmax fell 0.35 (40 iters) →
  0.166 (200 iters).
- **Cost:** **1008 SCF solves, 5863 s (98 min)** for a single, still-unconverged reaction — and a
  genuinely converged molecular TS needs a far tighter force criterion, i.e. many more iterations.
- **Conclusion:** reaching a real TS on a *raw DFT* surface is hours-per-reaction and impractical at
  any scale. This is the concrete case for a fast ML PES (and for solving the L3 dependency that
  currently blocks using it in the loop).

---

## What ran

- CI-NEB: 7 images, `k=1.0`, `climb_after=15`, `max_iter=200`, `fmax_tol=0.05` (Ha/Å).
- PES: `CachedDFTPES(("H","C","N"), pbe/sto-3g/RI, cpu)` — one SCF per geometry yields energy+gradient;
  fixed endpoints and repeat queries served from cache.
- Endpoints (held fixed, **not relaxed to minima** — no minimizer yet): reactant linear HCN;
  product a bent HNC-like guess (H off-axis near N, chosen so the initial band arcs and avoids
  dragging H through the C–N nuclei).

## Results

| Quantity | Value | Note |
|---|---|---|
| converged | **false** | fmax did not reach tol |
| fmax (final) | 0.166 Ha/Å | target 0.05 (itself loose; real TS ≈ 0.001–0.002) |
| iterations | 200 | hit the cap |
| SCF solves | 1008 | ~5 solves/iter after endpoint caching |
| wall-clock | 5863 s (98 min) | cpu, sto-3g |
| TS estimate energy | −91.9944 Ha | not a stationary point (forces non-zero) |
| TS geometry | H bridging: C–H 1.40, N–H 1.41, C–N 1.27 Å | correct HCN⇌HNC topology |
| H off-axis \|y\| | 0.91 Å | bent, no collinear coalescence |
| barrier vs nearest endpoint | 2.72 eV | endpoints unrelaxed → overestimate (lit fwd ≈ 1.1–1.5 eV) |

## Honest reading

**Validated (elsewhere, and consistent here):** the saddle-search algorithm (CI-NEB, analytic-
validated to a 3×10⁻⁴ Müller-Brown saddle), the DFT adapter (gradient vs finite-diff 1×10⁻⁵), and the
cache (byte-identical to uncached) are all correct. The *machinery* is not in question.

**Not achieved:** a converged transition state. The residual force (0.166 Ha/Å) is large; the run's
tolerance was inherited from the analytic benchmark and is far too loose for a molecule; and even it
was not met. The barrier is an overestimate because the endpoints were never relaxed to true minima.

**Why it didn't converge (all real, none dressed up):**
1. Plain CI-NEB + FIRE converges slowly near a shallow molecular saddle; 200 iterations is not enough.
2. `fmax_tol=0.05 Ha/Å` is wrong for molecules — a real criterion (~0.001–0.002 Ha/Å) is far tighter,
   needing many more iterations on the flat saddle region.
3. Endpoints were not relaxed minima, so the band spans an approximate path.
4. Fundamentally, each iteration is ~5 SCFs × ~5 s — the loop is dominated by DFT evaluation cost.

## What this motivates (next steps)

- **The fast ML PES (and the L3 unlock):** a trained PES evaluates in milliseconds, turning a
  many-hundred-iteration NEB from hours into minutes and making a tight force criterion affordable.
  The ML-PES adapter is blocked only by the L3 per-geometry-SCF dependence — solving that is the
  highest-leverage next milestone.
- **Saddle-search improvements (independent of PES):** a correct molecular `fmax` criterion; NEB
  resume / caller-supplied initial band (so a run can be continued or warm-started); endpoint
  minimization; optionally a better optimizer or more climbing images.

**Bottom line:** the pipeline demonstrably runs on real chemistry and finds the right *shape* of the
HCN⇌HNC saddle, but a converged TS on raw DFT is impractical — exactly the wall the ML foundation
model exists to break.
