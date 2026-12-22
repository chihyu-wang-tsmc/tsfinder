# Design — SPEC-v2 M2: MR-engine hardening (AVAS auto-active-space + stability)

Python 3.12, `uv`, same repo (`atomistic_foundation/`, reusing `ts_finder` + pyscf MR machinery).
Follows SPEC-v2 M1 (gate + real L3, merged). This is the **second SPEC-v2 milestone**: make the
multireference (MR) reference in `mr_label` *reliable and self-selecting*, so it can (a) produce
trustworthy MR labels without a hand-picked active space and (b) serve as the calibration reference
the gate needs. The gate half (M1) is done; this is the MR-engine half.

> **Why now:** `mr_label` today requires a hand-supplied `active_space=(n_elec,n_orb)` and does no
> stability check — the design (§5, §10) is explicit that "a shaky MR reference invalidates gate +
> eval" and mandates AVAS selection + a stability check + recording the active space. Without this,
> every MR label is a manual, unaudited guess. Gate calibration (M1's deferred item) can't proceed
> on unaudited references.

---

## 0. Grounding (measured on this pyscf during design)

- `pyscf.mcscf.avas` is available; `avas.avas(mf, ao_labels, verbose=0)` returns `(n_active_orb,
  n_active_elec, orbitals)` — verified: N₂/sto-3g with `["N 2p"]` → (7 orb, 8 elec) in ~0.5 s.
- **CASSCF(6,6)+NEVPT2 on N₂/sto-3g took ~42 s.** NEVPT2 is the cost bottleneck. Any stability
  check that re-runs CASSCF+NEVPT2 at multiple active spaces multiplies this. **Binding
  consequence:** CI tests must use tiny active spaces (CAS(2,2)-scale, H₂), and the expensive
  barrier-vs-active-space recomputation must be opt-in / `slow`-marked, not in the default suite.

---

## 1. Components

### `atomistic_foundation/mr/active_space.py` — AVAS auto-selection
- `select_active_space(mf, ao_labels: list[str], threshold: float = 0.2) -> ActiveSpace` — wraps
  `pyscf.mcscf.avas.avas`, returns a frozen `ActiveSpace(n_elec, n_orb, ao_labels, threshold,
  boundary_margin)`. `ao_labels` names the target valence AOs (e.g. `["C 2p", "S 3p"]`) — AVAS
  reduces the choice to "which atoms' valence shells matter", not "which orbitals".
- **Cheap stability signal (`boundary_margin`):** AVAS selects orbitals whose projection eigenvalue
  onto the target AOs exceeds `threshold`. Orbitals with eigenvalue *near* the threshold are the
  ambiguous ones — including/excluding them changes the space. `boundary_margin` = the smallest
  distance of any selected/rejected orbital's eigenvalue from `threshold`. A small margin ⇒ the
  active space is unstable to the threshold choice, cheaply and without any extra NEVPT2. (Verify
  at plan time that AVAS exposes the eigenvalues; if only via the `AVAS` class, use it.)

### `atomistic_foundation/mr/stability.py` — barrier-vs-active-space stability (opt-in, expensive)
- `active_space_stability(mf, base: ActiveSpace, functional_basis, *, deltas=(+1,)) -> StabilityReport`
  — runs CASSCF→NEVPT2 at the base space and at perturbed spaces (base n_orb ± delta), returns
  `StabilityReport(energies: dict, max_swing: float, stable: bool)` where `stable = max_swing <
  tol`. This is the rigorous "barrier-vs-active-space" check from design §10 — **expensive**
  (N× NEVPT2), so it is a separate opt-in function, `slow`-marked in tests, NOT called by default
  in `mr_label`. Honest: a marginal reference is reported as marginal, never silently trusted.

### `atomistic_foundation/pipeline/labeler.py` — `mr_label` enhancement
- `mr_label` gains `ao_labels=None`: if `active_space is None and ao_labels is not None`, auto-select
  via `select_active_space`; if both None, keep raising (unchanged discipline). Records the selected
  `active_space` AND the AVAS `boundary_margin` (as provenance in `tags`/level). Keeps the existing
  HF+CASSCF convergence guards. Does NOT auto-run the expensive stability check (opt-in), but the
  cheap `boundary_margin` always travels with the Record so a shaky selection is visible.

---

## 2. Honest-reporting rules (binding)

- A shaky MR reference must be *labeled* shaky, never silently trusted: `boundary_margin` (cheap)
  always recorded; `StabilityReport.stable=False` when the expensive check swings beyond tol.
- `mr_label` keeps refusing to emit without an active space source (`active_space` or `ao_labels`) —
  no fabricated/defaulted active space.
- Convergence guards unchanged: non-converged HF/CASSCF still raises (M1 fix preserved).
- AVAS `ao_labels` is a *chemistry input* — the code must not invent it. If a caller passes none
  and no explicit active space, raise (don't guess a default valence shell).
- Cost is honestly surfaced: the expensive stability check is opt-in and marked; the default path
  ships the cheap `boundary_margin` proxy, documented as a proxy (not a substitute for the full
  barrier-vs-space check).

---

## 3. KEY DESIGN DECISION — resolved (user delegated "你決定")

The design mandates a "barrier-vs-active-space stability check", but NEVPT2 costs ~40 s per run, so
a full check cannot live in the default/CI path. **Resolved split (empirically grounded — AVAS
exposes `occ_weights`/`vir_weights` vs `threshold`, verified on this pyscf):**
- **Default (cheap, always on):** AVAS `boundary_margin = min|weight − threshold|` over all target-
  projection weights — flags when the active-space *selection* is ambiguous (an orbital sits right
  at the AVAS threshold, e.g. N₂ vir_weight 0.228 vs threshold 0.20 → margin 0.028). Fast, no extra
  NEVPT2. Ships on every MR Record.
- **Opt-in (expensive, `slow`-marked):** `active_space_stability` — the rigorous barrier-vs-space
  recomputation, run deliberately on a candidate reference, never per-label.

`ao_labels` stays a **required chemistry input** (raise if absent — no guessed valence shell).
Recommended labels documented for the anchor chemistry (not hardcoded defaults): carbon radicals
`["C 2p"]`; tetravalent Si `["Si 3s", "Si 3p"]`. Tests use `["H 1s"]` on H₂-scale systems.
The `boundary_margin` is honestly a *selection*-stability proxy, NOT a *barrier*-stability guarantee
(documented in code); the opt-in check is the rigorous one when a reference must be trusted.

---

## 4. Tests (pytest, CPU-only; heavy MR marked `slow`)

- **AVAS selection (fast):** `select_active_space` on a small reference returns a sensible
  `ActiveSpace` (n_elec/n_orb > 0, ao_labels recorded); a case with an orbital near threshold yields
  a small `boundary_margin`; a clean case yields a large one. (H₂-scale / small, sub-second.)
- **Open-shell AVAS:** a doublet radical reference (UHF) selects an active space without error
  (verify AVAS open-shell path at plan time).
- **`mr_label` auto-select:** `mr_label(species, active_space=None, ao_labels=["H 1s"], …)` picks a
  space via AVAS, emits a Record carrying the selected `active_space` and `boundary_margin`
  provenance; `active_space=None, ao_labels=None` still raises.
- **Stability check (`slow`):** `active_space_stability` on a tiny reference returns a
  `StabilityReport` whose `energies` has an entry per space and whose `stable` flag reflects the
  swing vs tol. Marked `slow` (runs multiple NEVPT2).
- **Discipline preserved:** non-converged HF/CASSCF still raises; MR Record still carries its active
  space (existing M1 tests stay green).

---

## 5. Milestone & acceptance

**Accept:** `mr_label` can auto-select a valence active space via AVAS from `ao_labels` (no
hand-picked space), records the selected `(n_elec,n_orb)` + a cheap `boundary_margin` stability
proxy on every MR Record; an opt-in `active_space_stability` provides the rigorous
barrier-vs-active-space check honestly flagged; discipline + convergence guards preserved; CI green
on CPU (heavy MR `slow`-marked).

**Out of scope (deferred):** DMRG-NEVPT2 / block2 (for active spaces that outgrow CASSCF — design
§5, a later milestone); gate *calibration* against the MR references this produces (needs a labeled
set — the milestone after); automatic `ao_labels` inference from geometry/chemistry (kept a manual
chemistry input in M2); GPU MR.

---

## 6. Risks & caveats

- **NEVPT2 cost dominates.** The rigorous stability check is genuinely expensive; the cheap
  `boundary_margin` proxy is a *selection*-stability signal, not a *barrier*-stability guarantee.
  Documented as such — a large margin does not prove the barrier is converged w.r.t. active space.
- **AVAS quality = `ao_labels` quality.** Wrong target AOs → wrong active space. AVAS reduces but
  does not remove chemical judgment; `ao_labels` stays a human input.
- **Open-shell AVAS** needs verification (radicals are the anchor); flagged as a plan-time API check.
- **Small-basis / small-CAS CI tests** exercise the machinery, not production-scale references — the
  milestone proves the *plumbing + discipline*, not that any specific active space is physically
  converged (that's per-reference, at data-generation time).
