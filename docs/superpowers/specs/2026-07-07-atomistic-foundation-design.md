# Design — `atomistic-foundation`: universal PES pretraining → TS-finding fine-tune (pilot-first)

Python 3.12, `uv`, same repo (new `atomistic_foundation/` package, **reusing `ts_finder`**).
Builds on the GPU diagnosis (`docs/results/2026-07-06-first-gpu-diagnosis.md`), the TS pipeline
(`ts_finder`, SPEC v1), and the strong-correlation gate (SPEC v2).

> **Build scope of THIS cycle: M0 only** — the L1–L3 equivariant architecture + the data-pipeline
> scaffold + the invariance tests. Everything downstream (pretraining, fine-tune, the ~200 MR-
> labeled pilot TSs, the gate) is a multi-week GPU + expert-active-space campaign and is specified
> here for coherence, not built this cycle.

---

## 0. Idea

Pretrain a **universal PES foundation model** on cheap, large, mostly-benign data, then
**fine-tune it to find transition states** on Transition1x + a *small* self-synthesized set of
Si / open-shell-radical TSs, so it transfers to the target chemistry: **gas-phase organic incl.
silicon, and open-shell radicals**.

Core belief (from the whole design discussion): **the architecture builds in the physics that
CAN be built in (symmetries); data fills the physics that cannot; expensive labels
(multireference) are spent only on the hard few; a single strong-correlation gate is the pivot
for both inference and data triage.** Difficulty is never deleted — it is placed where we can pay
for it. **Pilot-first:** spend small, prove signal, then scale.

---

## 1. Where difficulty lives (the design invariants L1–L4)

- **L1 — Architecture builds in the symmetries (free OOD generalization).** E(3)/SE(3)
  equivariance (rotate/translate → energy invariant, forces co-rotate), permutation invariance,
  **energy conservation by construction** (scalar energy; forces = −∇E via autodiff), explicit
  long-range electrostatics/dispersion. Equivariant message-passing family (**MACE**). This is the
  real, data-independent source of OOD transfer.
- **L2 — Continuous physical element encoding (not one-hot).** Encode elements by nuclear charge,
  group, valence-electron count, covalent radius (alchemical embedding), so **Si sits at an
  interpolation point between C and Ge** rather than an unseen category. The only representation
  choice that gives an unseen element a chance.
- **L3 — Electronic-structure features as input (so correlation is visible).** Feed cheap
  electronic descriptors alongside geometry+element: **FOD, ⟨S²⟩ spin contamination, natural-
  orbital occupations**. Rationale: **static correlation is not a geometric property** — a purely
  geometric MLIP is blind to it by construction. These are **per-atom invariant scalars**, so they
  attach as node features without breaking equivariance. This also internalizes the SPEC-v2 gate
  into the representation rather than a hand-tuned external threshold.
- **L4 — Right labels where it matters + an honest gate.** Cheap DFT for the benign majority;
  **MR labels for the hard few** — no architecture invents physics absent from the training signal
  (an equivariant net trained only on single-reference DFT faithfully learns the *shadow* of that
  DFT). The **gate** (from L3 features) has a dual role: inference gatekeeper (flag "DFT
  untrustworthy" → MR fallback) and **training-data triage** (which synthesized points get MR
  labels). Honest limit: **the gate detects, it does not correct**, and is unreliable at the
  strongest-correlation boundary — operate at **high recall**.

> Conservation law (encode as docs): pretraining buys breadth / geometry generalization; it does
> NOT buy strong correlation. That ceiling stays at fine-tune time as MR-label cost + gate-boundary
> unreliability. Every layer is difficulty *placed*, not removed.

**Strategic rationale carried from discussion** (encode as docs): a foundation MLIP is a great
cheap *proposer / screener / applicability-domain* tool, but it learns the shadow of its training
DFT — it can't fix (and can hide) the strong-correlation problem, and is weakest exactly at
TS/radical regions. The smart uses: (a) foundation model as fast front-end + its *uncertainty* as
an extra gate signal; (b) learned atomic-environment embeddings for OOD clustering / active
learning ("is this OOD point near a known cluster?"), which is the ML twin of the QM gate; (c)
extend "modeling the molecule" from nuclear geometry to **electronic structure** (L3) so
correlation is even representable.

---

## 2. Dependency chain (honest — read before planning downstream)

This project sits ATOP two others that are only partly built in this repo:
- **SPEC v1 (`ts_finder`) — TS pipeline.** M1 (SCF/gradient engine) is on `master`; M2 (Hessian,
  NEB/OptTS, IRC, INV-5 validation) is on `feat/ts-finder-m2` and **unfinished**: the H3 TS
  validates (3/3 INV-5) but the real **CH₄+CH₃S• radical TS is unresolved** (TS-opt thrashes near
  a flat saddle). Phase-3 data synthesis needs a *reliable* TS-finder — currently shaky on exactly
  the anchor chemistry.
- **SPEC v2 — the gate + MR engine. NOT BUILT.** No gate module, no CASSCF/NEVPT2 machinery exists
  yet. Phase-3 fine-tune (MR labels + gate triage) depends on it.

**Consequence:** M0 (architecture + pipeline scaffold) is largely independent of the gate/MR and
of M2's search layer — it reuses only `ts_finder.method` (SCF/gradient/**Hessian**, on the M2
branch) for DFT labeling and `ts_finder.io.species` (INV-1). So M0 is buildable now; Phases 2–4
are blocked on (a) a reliable TS pipeline and (b) building the SPEC-v2 gate + MR engine.

---

## 3. Pilot-first structure

```
Phase 0 (M0)  architecture + data pipeline           <-- THIS cycle
Phase 1 (M1)  pretraining-data synthesis (~50-100k, cheap)
Phase 2 (M2)  pretrain the PES foundation model (E + F + partial curvature)
Phase 3 (M3)  fine-tune to TS finding: Transition1x + PILOT ~200 synthesized TS
── DECISION GATE (M4) ──  signal on radicals & tetravalent Si vs Transition1x-only baseline?
   yes → Phase 4 (M5)  expand to ~1000 (+ hypervalent Si + active learning + larger pretrain)
   no  → cheap breakdown analysis (embedding / ridge coverage / correlation) → fix L1–L3
```

The decision gate makes a wrong guess cheap: learn at pilot cost, not after burning the MR budget.

---

## 4. M0 — architecture + pipeline scaffold (the build)

**`atomistic_foundation/model/`**
- `element_features.py` — **L2**: `element_descriptor(symbol) -> vector` of (Z, group,
  valence-electrons, covalent-radius), normalized. Pure/testable. Hosts the **"Si between C and
  Ge"** interpolation test.
- `electronic_features.py` — **L3**: the per-atom electronic-feature schema
  `ElectronicFeatures(fod, s_squared_atom, no_occ_dev, …)` + `assemble(calc) -> per-atom array`.
  Per-atom invariant scalars. (Computing FOD/NO-occupations from a real calc is a pipeline
  concern; here we define the schema + assembly + a "these are node-invariant" contract.)
- `pes_model.py` — wraps **mace-torch**: builds a MACE equivariant backbone (L1 for free), injects
  L2 element descriptors + L3 electronic features as **node scalar features**, scalar-energy head,
  forces via autodiff, a Hessian path. Small enough to run on CPU for the invariance tests.

**`atomistic_foundation/pipeline/`**
- `record.py` — pure dataclass: geometry, element descriptors, electronic features,
  energy+forces(+curvature subset), level-of-theory, sampling-origin tag (equilibrium / bond-scan
  / normal-mode / perturbation / NEB-snippet), element/open-shell tags. MR records additionally
  carry `active_space=(n_elec,n_orb)`.
- `sampler.py` — geometry sampler emitting **equilibrium AND non-equilibrium** (bond-scan,
  normal-mode displacement, perturbation) from a seed structure. Deterministic (seeded). Testable.
- `labeler.py` — `dft_label(species, cfg, backend) -> Record` via **GPU4PySCF** (reuse
  `ts_finder.method`: energy+forces+Hessian, RI on); `mr_label(species, active_space, …) -> Record`
  via **CASSCF→NEVPT2** with the **active-space recorder** — `mr_label` **refuses to emit without
  `(n_elec,n_orb)`** and records a stability note.

**Reuse:** `ts_finder.method` (SCF/gradient/Hessian), `ts_finder.io.species` (INV-1 parity). No
duplication of the QM engine.

---

## 5. Evidence-based defaults (mark as defaults in code, not decisions)

- **Cheap label level:** ωB97X-D / def2-TZVP, RI on, one consistent level across pretraining +
  tetravalent-Si (range-separated hybrid: robust for open-shell / bond-breaking / non-equilibrium,
  which we oversample — NOT B3LYP). Consistency > absolute accuracy.
- **MR reference:** CASSCF→NEVPT2 primary; DMRG-NEVPT2 (block2) when the active space outgrows
  CASSCF. Active space via **AVAS**; **record `(n_elec,n_orb)` for every MR result**; barrier-vs-
  active-space stability check. A shaky MR reference invalidates gate + eval — guard above method.
- **Sizes:** pretrain ~50–100k (pilot); pilot fine-tune ~200 (120 radical HAT [MR] + 80
  tetravalent Si [CCSD(T)]); expansion ~1000 (400 radical / 350 tetravalent Si / 150 hypervalent
  Si / 100 active-learning). Anchor: `CH4+CH3S•` family + basic tetravalent organosilicon.
- **Architecture:** mace-family backbone + continuous element descriptors + electronic-feature
  inputs.

---

## 6. Evaluation (`eval/`) — measure WHERE the wall is, not one number

Three held-out splits, reported separately: **Transition1x holdout** (the TS skill, in-domain);
**tetravalent Si** (same-group interpolation + pretraining transfer); **hypervalent Si + open-
shell radicals** (hardest OOD; tests gate + MR fallback). Metrics per split: **TS success rate**
(INV-5: one imag freq of correct character + IRC match); **barrier error vs MR** (MAE + dist); **TS
geometry RMSD**; **gate recall/precision/AUC**; **fallback trigger rate**. Decision-gate headline:
pilot transfer on radical + tetravalent-Si vs the Transition1x-only baseline.

---

## 7. Tests (pytest, CPU-only CI; torch on CPU for invariance tests)

**M0 tests:**
- Architecture invariants: energy invariant / forces equivariant under random
  rotations+translations+permutations (numerical); `forces == −∇E` (autodiff vs finite-difference);
  **element-descriptor places Si between C and Ge** in feature space. **The invariance tests must
  pass WITH the L2/L3 extensions added** — proving we extended mace without breaking the physics.
- Pipeline: sampler emits both equilibrium and non-equilibrium geometries; record schema round-
  trips; MR record always carries `(n_elec,n_orb)`, refuse otherwise; INV-1 parity reused from
  `ts_finder` (35 e⁻ → doublet).
- Integration (cheap engine, CPU PySCF): pipeline emits one DFT-labeled point (energy+forces) and
  one MR-labeled point (tiny active space, carries its active space).

**Later milestones** add the gate math (SPEC-v2 tests), pretrain held-out error, fine-tune → a
validated TS on the `CH4+CH3S•` fixture, the three eval splits.

---

## 8. Dependencies

`uv`, Python 3.12. New (M0): **`mace-torch` + `torch` + `e3nn`** (resolves cleanly on py3.12 —
verified; actual install is multi-GB CUDA torch). Reuse: `ts_finder` (→ pyscf/gpu4pyscf).
Later: `pyscf-forge`/NEVPT2, `block2`+`dmrgscf`, `scikit-learn`; optional `xtb`. CI + tests
CPU-only. Pin + record versions, DFT level, and every MR active space.

---

## 9. Milestones & acceptance

- **M0 — architecture + pipeline (THIS cycle).** L1–L3 model + data-pipeline scaffold. *Accept:*
  rotation/permutation invariance + `force=−∇E` tests pass (WITH L2/L3 extensions); Si-between-C-Ge
  embedding test passes; pipeline emits a labeled point (DFT and MR, MR carries its active space).
- **M1 — pretraining data (~50–100k).** Coverage: equilibrium+non-equilibrium + Si/radical; one
  consistent level.
- **M2 — pretrain** (E+F+partial curvature). Smooth PES on a bond-scan sanity case.
- **M3 — pilot fine-tune** (Transition1x + ~200). Validated TS on `CH4+CH3S•`; eval on all 3 splits.
- **M4 — DECISION GATE.** Report: pilot transfer (radical + tetravalent-Si) vs Transition1x-only
  baseline; go/no-go + (if no-go) localized breakdown.
- **M5 (conditional) — expansion** to ~1000 (+ hypervalent Si + active learning).

**Definition of done (pilot):** the M4 report answers, with numbers on ≥3 eval splits, whether
"cheap PES pretraining → TS fine-tune" transfers to open-shell radicals + tetravalent Si better
than Transition1x-only — while honestly locating where it fails, at pilot cost. CI green.

---

## 10. Risks & honest caveats (encode as docs)

- **Label ceiling is the hard limit.** No architecture invents physics absent from labels; strong-
  correlation reactions need MR labels or they teach a wrong barrier. Pretraining defers this to
  fine-tune, doesn't remove it.
- **MR reference quality = active-space quality.** Record it; check stability; treat marginal as
  marginal. A shaky reference makes gate + eval meaningless.
- **Gate detects, doesn't correct**, and fails at the strongest-correlation boundary — high recall,
  prefer over-escalation.
- **Hypervalent Si may be unreachable by transfer** — a degree of freedom absent from the carbon
  world; tetravalent-Si success does NOT imply hypervalent success (separate eval split, Phase-4
  stress test).
- **Equivariant models cost more** to train — the symmetry win trades data cost for training cost.
- **Upstream not ready:** the reliable TS pipeline (M2) + the SPEC-v2 gate + the MR engine must be
  built before Phase 3 can run. M0 does not depend on them.
- **Pilot conclusions are scoped** — ~200 TSs give indicative signal, not proof; the decision gate
  is go/no-go on *direction*.
- **Scope boundary:** gas-phase organic incl. Si; metals/surfaces are out (periodic/plane-wave — a
  different engine and project).
