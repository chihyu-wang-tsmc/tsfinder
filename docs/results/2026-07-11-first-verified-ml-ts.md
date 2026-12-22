# First ML-found transition state, rigorously verified (HCN → HNC)

**Run date:** 2026-07-11 · **Method:** CI-NEB on `MLPES` (trained `PESModel`, hidden_scalars=16) from a
chemically-motivated arc `initial_band` · **Labels:** pbe/sto-3g/RI · **System:** HCN → HNC

> **Scope — read first.** This is a **positive** result: CI-NEB on a learned surface produced a
> geometry that is a **true first-order saddle of the real DFT surface**, verified by an independent
> DFT Hessian with passing minima controls. It supersedes the negative result in
> `2026-07-11-first-ml-ts-attempt.md`. Read §"What this does NOT show" — the caveats are large, and
> the speed accounting is **negative** for a single reaction.

---

## Headline

**The ML-proposed TS is a genuine first-order saddle: DFT fmax 0.0331 Ha/Å, above both endpoints, and
exactly one negative vibrational mode — with both minima controls passing.**

| check | result | verdict |
|---|---|---|
| stationary on the real surface | DFT fmax = **0.0331** Ha/Å (criterion < 0.05, set in advance) | pass (loose bar) |
| barrier top | DFT energy above **both** endpoints | pass |
| **true saddle signature** | vibrational eigenvalues **[−0.4879, 1.2575, 5.2837]** → **exactly 1 negative** | pass |
| control: HCN minimum | [0.2965, 0.2965, 1.9758, 9.9994] → 0 negative | pass |
| control: HNC minimum | [0.2018, 1.9877, 8.7661] → 0 negative | pass |

Previous attempt for comparison: DFT fmax **1.42** (not stationary, no real saddle).

## Result detail

- **ML TS geometry:** C–H 1.308, N–H 1.357, C–N 1.286 Å — H **bridging** the C–N bond (arc θ=92.4,
  r=1.167). Matches the crude stage-1 grid barrier top (θ≈100, r≈1.20, E=−0.4329) independently.
- **Surface accuracy:** held-out force-MSE **1.55e-4** (RMS force error 0.0124 Ha/Å), explaining
  **99.87%** of the force variance (predict-the-mean baseline: 0.11647).
- **ML vs DFT energy at the ML TS:** −0.4293 vs −0.4309 Ha → **|diff| 0.0016 Ha (0.04 eV)**.
- **Barrier:** +2.85 eV vs HCN (at pbe/sto-3g).
- **CI-NEB on the learned surface: 37.5 s** (a DFT-driven NEB on this system was ~98 min).

## What made the difference (vs the failed first attempt)

Three root causes were named in the negative result; all three were addressed, plus one that was
missed entirely:

1. **Endpoints are not minima** → fixed by the FIRE minimizer (M14): HCN fmax 0.283→0.024,
   HNC 1.390→0.022. Both are now verified true minima (0 negative modes).
2. **Naive linear-interpolation dataset** → replaced by a grid over the **true reaction coordinate**
   (H migrating on an arc of radius r about the C–N midpoint: θ×r×d_CN), which covers reactant,
   product, **and** the bridging-TS region. Filtered to fmax ≤ 2.0 (drops grid-corner collisions where
   H sits 0.275 Å from C/N; keeps all 36 near-TS points).
3. **Model capacity** → hidden_scalars 4→16. This was a **real** effect: at equal data and steps,
   hs=4 plateaued while hs=8 kept improving. But **hs=32 was worse than hs=16** (force-MSE 8.6e-4 vs
   1.6e-4) — capacity is **not** monotonic at 173 training examples.
4. **MISSED in the original diagnosis — the initial band.** `cineb` interpolated the band **linearly**,
   which for HCN→HNC drags the H straight through C and N — the band *started* in the non-physical
   region. Fixed by `cineb(initial_band=...)` with an arc path (cf. ASE's IDPP, which exists for this
   exact reason).

Two measurement/analysis bugs were caught by controls, not by inspection — recorded because both would
have produced a confident wrong answer:

- **Training cost estimates were garbage.** A probe timed training *without* `opt.zero_grad()` under
  `create_graph=True`; the accumulated `.grad` kept the graph alive and it grew each iteration. The
  measured per-config costs were also dominated by e3nn JIT compilation (non-monotonic in model size:
  hs=4 measured *slower* than hs=8). Real warm training is ~1–2 s/epoch. No conclusion rests on those
  numbers.
- **The Hessian mode count had two bugs.** (a) The raw Cartesian Hessian showed **2 negative modes at
  the HCN minimum** — rotational modes contaminated by the residual gradient at fmax 0.024; fixed by
  projecting translations/rotations out. (b) After projecting, the code sliced the *largest* n_vib
  eigenvalues — but `eigvalsh` sorts ascending, so a saddle's negative mode sorts *below* the
  projected-out ~0 modes and was **silently dropped**. This bug is invisible on minima (their vib modes
  are all positive, hence largest) and lies **only at saddles** — i.e. only on the claim under test,
  in the false-negative direction. Fixed by diagonalizing H restricted to an orthonormal basis of the
  trans/rot complement. **Both bugs were caught by the minima controls, not by reading the code.**

## What this does NOT show

- **The speed accounting is negative for a single reaction.** CI-NEB on the learned surface is 37.5 s
  vs ~98 min for DFT-NEB — but building the surface cost ~350 SCFs (~42 min) plus training (~70 min).
  **Finding this one TS via ML was slower than just running the DFT NEB.** The ML route only wins if
  the surface is amortized over many searches, or comes from a pre-trained model — which is the point
  of the foundation-model goal, but is **not demonstrated here**.
- **Large chemical prior was supplied by hand.** The (θ, r, d_CN) grid *and* the arc initial band were
  designed knowing that H migrates around the C–N axis. This is **not** an automatic/general TS
  finder; it shows the pipeline **can** find a verified TS **given** a well-parametrized reaction
  region. Removing that prior is the open problem.
- **CI-NEB did not converge on the learned surface** (`converged=False`, fmax_ML 0.0586 at the 800-iter
  cap, tol 0.01). The reported TS is the highest-energy image of a **non-converged** band; it validates
  anyway. (Note `cineb`'s fmax is a whole-image force-vector norm, not the per-atom fmax used for DFT
  validation — a known inconsistency, still deferred.)
- **The stationarity bar was the loose one.** 0.0331 Ha/Å passes the pre-registered < 0.05, but a
  tightly converged TS wants ~0.002 Ha/Å (= 0.05 eV/Å), ~17× tighter. The **mode signature** is
  unambiguous (−0.488 vs a ~0.011 contamination noise floor), so this *is* a first-order saddle — but
  it is not a tightly converged one.
- **Toy level of theory.** pbe/sto-3g; the +2.85 eV barrier vs a literature HCN→HNC barrier of roughly
  1.9–2.2 eV. The claim is internal ("a true saddle of *this* DFT surface"), not chemical accuracy.
- **One reaction, one system, 3 atoms.** No generalization claim whatsoever.

**Bottom line:** the saddle-search pipeline is now proven end-to-end — a learned surface, searched by
CI-NEB, yields a geometry that independent DFT confirms is a true first-order saddle. The remaining
gap to the project's actual goal is **not** the machinery: it is (a) removing the hand-supplied
reaction-coordinate prior and (b) a surface that transfers, so the one-time DFT cost is amortized
rather than re-paid per reaction.
