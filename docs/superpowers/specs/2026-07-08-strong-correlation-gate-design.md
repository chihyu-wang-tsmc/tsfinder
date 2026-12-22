# Design — SPEC-v2 M1: strong-correlation gate + real per-atom L3 features

Python 3.12, `uv`, same repo (`atomistic_foundation/`, reusing `ts_finder.method`).
Follows M0 + pipeline-wiring (both merged to `master`). This is the **first milestone of SPEC-v2**
(the gate + MR engine), scoped to the two pieces the v3 design (§2) says are "NOT BUILT" and that
are tightly coupled: **making L3 features real** (they are currently zero-filled) and **the gate
detector** that consumes them. MR-engine hardening (AVAS auto-active-space, barrier-vs-active-space
stability) is a separate later milestone — the MR *labeling* primitive already exists (`mr_label`
runs CASSCF→NEVPT2 with an active-space guard).

> **Why now / why this scope:** L3 features are the gate's input and the model's correlation-
> awareness. Right now `labeler.py` zero-fills them, so the L3 channel is plumbing without physics
> and the gate cannot exist. This milestone makes L3 physical and builds the detector on top — the
> smallest slice that turns "DFT untrustworthy?" from an unanswered question into a computed,
> inspectable signal. It reuses the DFT engine and runs on CPU in CI.

---

## 0. What already exists (grounding — verified in code)

- `ts_finder.method.backends.ScfResult` already carries **`s_squared`** (⟨S²⟩) and
  **`homo_lumo_gap`**, both computed from the converged `mf` inside the backend. Two of the
  classic strong-correlation proxies are therefore already available per SCF, for free.
- The backend exposes the converged wavefunction via `_attempt_mf(species, cfg, strategy)` → `mf`
  (used by the gradient/Hessian paths). Natural-orbital occupations and spin densities are
  extractable from `mf` by the same pattern `_homo_lumo_gap(mf)` already uses.
- `atomistic_foundation.model.electronic_features` declares the schema
  `ElectronicFeatures(fod, s_squared, no_occ_dev)` (`FEATURE_DIM=3`, per-atom invariant scalars)
  and `assemble(...)`. This milestone fills these with real numbers.
- `labeler.dft_label` currently sets `electronic_feat=np.zeros((n,3))` — the documented M0 deferral
  this milestone closes.

---

## 1. Where difficulty lives (honest framing, carried from v3 §1 L3/L4)

Static correlation is **not a geometric property** — a purely geometric MLIP is blind to it. The
gate makes it *visible* from cheap electronic descriptors, but the gate **detects, it does not
correct**, and is **unreliable at the strongest-correlation boundary**. Therefore it is tuned for
**high recall** (prefer over-escalation to MR): a false "MR-needed" wastes a label; a false
"DFT-fine" teaches a wrong barrier. The descriptors are **proxies, not ground truth** — ⟨S²⟩, a
small HOMO–LUMO gap, and natural-orbital occupations near 1 are *symptoms* of multireference
character, correlated with but not equal to it.

---

## 2. Components

### `atomistic_foundation/pipeline/electronic.py` — real L3 feature computation
Reuse the converged `mf` from the engine (via a small backend accessor; see §4 API note) and
compute the three per-atom scalars the schema already declares:

- **`s_squared` (per atom):** the molecular ⟨S²⟩ spin contamination (`ScfResult.s_squared`) is a
  *global* quantity; decompose it to per-atom via the **atomic spin population** (Mulliken or
  Löwdin spin density on each atom, `|ρ↑−ρ↓|` per atom). Honest note in code: this is an
  atom-projection of an inherently-molecular quantity, not a rigorous per-atom ⟨S²⟩.
- **`no_occ_dev` (per atom):** natural-orbital occupations `n_i` (eigenvalues of the 1-RDM);
  deviation from the closed-shell ideal (0 or 2) measures multireference character
  (`min(n_i, 2−n_i)` summed over orbitals localized on each atom, projected by atomic population).
  Occupations near 1 ⇒ strong correlation.
- **`fod` (per atom):** **fractional occupation density** from a **finite-temperature DFT** single
  point (electronic temperature ~5000 K) integrated over each atom's basins/population. FOD is the
  standard cheap strong-correlation descriptor (Grimme). Honest scope note: requires one extra
  finite-T SCF; if that proves heavy for M1, ship `s_squared` + `no_occ_dev` real and keep `fod` a
  documented approximation (e.g. proportional to `no_occ_dev`) — **the schema stays (n,3)**, and
  which components are rigorous is recorded per Record.

Output: `compute_l3(species, cfg, backend) -> np.ndarray (n,3)`, consumed by `labeler.dft_label`
(replace the zero-fill). Deterministic; pure post-processing of a converged SCF.

### `atomistic_foundation/gate/detector.py` — the strong-correlation gate
- `GateVerdict` (frozen): `mr_recommended: bool`, `signals: dict[str,float]` (the raw proxies that
  fired: ⟨S²⟩ deviation, HOMO–LUMO gap, max NO-occ deviation, FOD integral), `reason: str`.
- `assess(scf_result, l3_features, *, thresholds=DEFAULT) -> GateVerdict` — a **transparent,
  high-recall** rule over the proxies: flag MR if ANY proxy crosses its threshold (OR-of-symptoms,
  not a tuned blend — recall over precision by construction). Every verdict carries the signals
  that produced it, so it is inspectable, not a black box.
- `DEFAULT` thresholds are **defaults marked in code, not decisions**: ⟨S²⟩ deviation from S(S+1)
  above a small tolerance; HOMO–LUMO gap below ~1–2 eV; any NO occupation within a band of 1;
  nonzero FOD. Tunable; the milestone does not claim calibrated thresholds — it claims a correct,
  inspectable, high-recall *mechanism*.

**Dual role (v3 §1 L4):** the same `assess` serves (a) inference gatekeeping ("this DFT point is
untrustworthy → MR fallback") and (b) **training-data triage** (which sampled geometries in
`build_dataset` get earmarked for `mr_label`). This milestone builds the mechanism + (a); wiring
(b) into `build_dataset` is a one-function follow-up once thresholds are trusted.

---

## 3. Honest-reporting rules (binding)

- The gate **never claims to correct** correlation — `GateVerdict` only ever *flags*. No code path
  may substitute a gate verdict for an MR label.
- Every verdict exposes its triggering `signals` — no hidden single-number score.
- `compute_l3` records **which components are rigorous vs approximated** (esp. `fod`) so a consumer
  never mistakes an approximation for a measured quantity. If `fod` ships approximate, say so in
  the Record/level metadata, not silently.
- Reuse the engine's converged `mf` — do **not** run a second independent SCF that could disagree
  with the labeled energy (except the deliberate finite-T SCF for FOD, which is a distinct,
  documented calculation).
- No fabricated features from a non-converged SCF: `compute_l3` requires `ScfResult.converged`.

---

## 4. API note (verify at plan time, like the pysisyphus/mace tasks)

The backend currently exposes `_attempt_mf` (underscored). This milestone needs a converged `mf`
(or the derived spin-density + 1-RDM natural occupations) as a **public** engine output. Plan-time
decision: either (a) add a small public accessor on `Backend` that returns the converged `mf` (or
a typed `WaveFunction` view: spin densities + NO occupations), reusing the existing ladder walk, or
(b) extend `ScfResult` with the per-atom arrays computed inside the backend (where `mf` already
lives, as `s_squared`/`homo_lumo_gap` already are). Option (b) keeps `mf` from leaking across the
engine boundary and matches how ⟨S²⟩ is already surfaced — **preferred**, verify feasibility first.

---

## 5. Tests (pytest, CPU-only)

- **L3 reality (`test_electronic.py`):** on a **closed-shell benign** case (H₂ or H₂O at
  equilibrium, sto-3g), `compute_l3` returns near-zero `s_squared`/`no_occ_dev` (DFT-fine); on a
  **stretched/spin-contaminated** case (stretched H₂ singlet, or an open-shell radical), the
  proxies rise measurably. Assert the *direction* (benign ≪ correlated), not calibrated values.
- **Per-atom shape + invariance:** `compute_l3` returns `(n,3)`; values are permutation-consistent
  with atom order; a rotated geometry gives the same per-atom scalars (they are invariant).
- **Gate high-recall (`test_gate.py`):** `assess` flags `mr_recommended=True` on the correlated
  case and `False` on the benign closed-shell case; every verdict's `signals` dict contains the
  four proxies; flipping any single proxy above threshold flips the verdict to True (proves the
  OR-of-symptoms / high-recall design, not a blend).
- **Honest metadata:** if `fod` ships approximate, a test asserts the Record/level records that
  fact.
- **Integration:** `dft_label` now emits **nonzero, finite** `electronic_feat` on a correlated
  case (closing the zero-fill), and `build_dataset` records still round-trip through the model.

---

## 6. Milestone & acceptance

**Accept:** `compute_l3` produces real, finite, direction-correct per-atom L3 features from a
converged SCF (benign ≈ 0, correlated > 0), rigorously or with honestly-flagged approximation;
`dft_label` emits them instead of zeros; the gate `assess` returns an inspectable high-recall
verdict (benign→no-MR, correlated→MR) whose signals are exposed; CI green on CPU.

**Out of scope (deferred, unchanged):** AVAS auto-active-space + barrier-vs-active-space stability
(MR-engine hardening — a later SPEC-v2 milestone); DMRG path; wiring gate-triage (role b) into
`build_dataset`; threshold *calibration* against a labeled MR set (needs MR data — a Phase-3
concern); the large data campaign; M2's CH₄+CH₃S• TS.

---

## 7. Risks & caveats

- **The gate is heuristic and uncalibrated in M1.** It ships a correct, high-recall *mechanism*
  with default thresholds, not validated precision/recall numbers — those need a labeled MR set
  (deferred). Claiming otherwise would overstate it.
- **Per-atom decomposition of global quantities (⟨S²⟩) is an approximation** (population-based);
  documented in code, not hidden.
- **FOD may ship approximate in M1** if the finite-T SCF is too heavy for CI; the schema is stable
  either way, and the approximation is flagged per Record.
- **Proxies miss cases at the strong-correlation boundary** (the honest limit from v3 §1 L4) —
  high recall reduces but does not eliminate false "DFT-fine"; only MR labels close that, and the
  gate never pretends to.
