# Design — `ts-finder`: scientific TS pipeline + strong-correlation **gate experiment**

**Continues from** `docs/results/2026-07-06-first-gpu-diagnosis.md`. Python 3.12, `uv`, same
repo as `gpu_dft_diagnose` (new `ts_finder/` package). Real runs need the NVIDIA RTX PRO 6000
Blackwell box (GPU4PySCF 1.7.x / PySCF 2.13.x); CI + tests run CPU-only on PySCF.

> **Build scope of THIS cycle: M1 only** (the `method/` engine + `io` parity rule, proven on
> the CH₄+CH₃S• fixture and a Si molecule). The rest of the vision (M2–M5) is specified here for
> coherence but each is its own plan + real-GPU scientific campaign — it cannot be produced in a
> single code pass, and fabricating MR barriers / a validated-TS dataset would invalidate the
> Q3 gate (§12 risk #1).

---

## 0. Settled context (from the diagnosis)

1. **Performance is closed — Disease A.** Molecular Gaussian-basis DFT via **GPU4PySCF** is the
   right engine at our sizes; the cure is **RI / density-fitting ON + GPU** (~22× stacked, zero
   custom kernels). **No kernel work, no further scaling study** unless a genuinely large
   (thousands-of-bf) target appears. This project is **scientific**, not performance.
2. **Scope fixed by vendor:** gas-phase **organic** molecules **including silicon (Si)**.
   **Metals / surfaces are out of scope** (a separate periodic/plane-wave project).
3. Generative TS models (RitS, CHNOSFP) don't cover Si and are OOD for open-shell radicals —
   **dropped** from the method path (optional OOD-demo baseline only, not built here).

The one remaining hard problem: **open-shell radical strong correlation** (static correlation /
small gap), where single-reference (SR) DFT is unreliable.

---

## 1. The experiment — three questions (priority order)

- **Q1 — Does the QM pipeline work on our chemistry?** UKS-DFT (RI, GPU) + NEB-TS + IRC finds
  **validated** TSs for gas-phase organic reactions incl. Si and open-shell radical HAT.
  *Metric: TS success rate.*
- **Q2 — How wrong is SR-DFT where it should fail?** On the strongly-correlated subset,
  quantify SR-DFT barrier error vs a **multireference (MR)** reference. *Metric: barrier-error
  distribution, split by subset.*
- **Q3 — (HEADLINE) Can a *cheap* diagnostic reliably flag when SR-DFT is untrustworthy?** Ground
  truth `SR_unreliable := |ΔE‡_SR − ΔE‡_MR| > τ`; test whether cheap diagnostics (FOD, ⟨S²⟩, KS
  gap, NO occupations, …) predict it. *Metric: precision / recall / ROC-AUC per diagnostic and
  combinations.*

Q3 unlocks the workflow: if a cheap gate is reliable → run cheap GPU DFT everywhere, escalate to
expensive MR **only when the gate fires**. The project's primary output is the answer to Q3, with
numbers and honest caveats.

---

## 2. Invariants (defined fresh here; tested rules)

- **INV-1 — parity→spin.** Total electron count parity sets the minimum multiplicity; **odd
  electrons ⇒ open-shell ⇒ UKS, never RKS/RHF.** Multiplicity is computed from charge + atoms
  (or user-pinned to a valid parity), never guessed. The 35 e⁻ fixture ⇒ doublet. *(unit-tested)*
- **INV-2 — atom-map completeness.** Every heavy atom and the migrating H has a consistent
  reactant↔product map; unmapped/duplicated maps are a hard error.
- **INV-3 — atom-ordering consistency.** Reactant, TS-guess, and product share one atom ordering
  so gradients / Hessians / IRC endpoints are comparable index-by-index.
- **INV-4 — migrating atom identified.** For HAT/transfer reactions the transferring atom is
  explicitly located and carried through geometry + validation.
- **INV-5 — validation gate.** A TS is *validated* only with (a) exactly one imaginary frequency
  of the correct character (motion along the migrating coordinate) **and** (b) IRC endpoints
  whose bond-graphs match the mapped reactant/product.
- **INV-6 — strong-correlation guard.** No SR barrier is emitted as trustworthy without its
  gate-diagnostic values attached; where the gate fires the result is marked *escalate to MR*.

M1 implements **INV-1** (+ the method engine). INV-2/3/4 are `io`/`geom` (M2), INV-5 is
`validate` (M2), INV-6 is `gate` (M4).

---

## 3. Architecture

```
ts_finder/
  io/        # SMILES + atom-map parse, Species, parity→multiplicity (INV-1), reaction typing, Si-aware
  geom/      # endpoints from mapped SMILES + three-center HAT guess (INV-2/3/4)
  method/    # GPU4PySCF UKS + RI + SCF-robustness; energy/grad/Hessian/freq   <-- M1
  search/    # NEB-TS / OptTS + IRC
  validate/  # one-imag-freq (correct character) + IRC graph-match (INV-5)
  mr/        # CASSCF/NEVPT2 + DMRG hook; AVAS active-space; reference barriers
  gate/      # cheap diagnostics + ground-truth labeling + ROC/precision/recall (INV-6)
  bench/     # dataset loader, experiment runner, metrics
  report/
  cli.py
tests/
data/        # S0/S1/S2 manifests + references (with recorded active spaces)
```

Reuse boundary: the `gpu_dft_diagnose` backend is single-point-**RKS-energy** only, so
`ts_finder/method/` is a fresh, purpose-built layer (UKS-aware, RI-default, energy+gradient,
SCF-health). Reuse only standalone helpers (nvidia-smi/GPU-model, version stamping) by import;
no coupling to the diagnosis runner internals.

---

## 4. `method/` — the M1 build (detailed)

**Engine:** GPU4PySCF (real) / PySCF (CI). **RI / density-fitting ON by default.** **UKS
whenever `mult>1`** (INV-1). Default functional `wB97X-D`, basis `def2-TZVP` (`def2-SVP` for
path-finding), matching auxiliary basis for RI. **Si support:** def2 family covers Si — assert
Si is covered by the chosen basis/aux and add Si-containing sanity cases.

**Components (each small, one responsibility):**
- `io/species.py` — `Species(charge:int, atoms:tuple[(sym,x,y,z)], mult:int)`;
  `electron_count(atoms, charge)`, `multiplicity_from_parity(atoms, charge, pin=None) -> int`
  (enforces parity, returns minimum valid or a pin of correct parity, raises on parity mismatch);
  `requires_uks(mult) -> bool`. Si-aware element→Z table.
- `method/config.py` — `MethodConfig(functional, basis, aux_basis, df=True, uks=None,
  robustness=RobustnessConfig)`; `uks` auto-derived from mult when None.
- `method/scf.py` — `run_scf(species, cfg, backend) -> ScfResult(energy, converged, n_iter,
  s_squared, homo_lumo_gap, n_bf, log, escalations)`. Picks UKS when `mult>1` (INV-1), RI on.
- `method/robustness.py` — the **SCF robustness ladder** (M1 headline; radicals are the pain):
  1. SAP / superposition-of-atomic-densities initial guess.
  2. If not converged → **stability analysis + follow-to-stable** (internal→external instability).
  3. Retry with `level_shift` + `damping`.
  4. Small-basis → target-basis density projection as the initial guess.
  5. If still not converged → **flag `converged=False`** honestly; never return an inflated
     energy. Every escalation step recorded in `escalations`.
- `method/gradient.py` — analytic nuclear gradient (UKS+RI) for the converged state.
- `method/backends.py` — `cpu` (PySCF) / `gpu` (GPU4PySCF) behind one interface; `get_backend`.

**M1 explicitly excludes** Hessian/frequency (M2, where INV-5 validation needs them) and any
TS search.

---

## 5. Dataset (`data/`) — M2+ (specified, not built in M1)

Manifest of small gas-phase reactions (tens of atoms, MR-affordable), tagged for slicing:
- **S0 — closed-shell organic controls** (~10–15): SR-safe *negative class*. Ref: **CCSD(T)/
  def2-TZVP** (or in-domain literature/Transition1x).
- **S1 — open-shell radicals** (~10–15) incl. the fixture `CH4 + CH3S• → CH3• + CH3SH` (35 e⁻,
  doublet); HAT / β-scission, a spread of correlation strength. Ref: **MR** (CASSCF→NEVPT2, or
  DMRG-NEVPT2 for larger active spaces).
- **S2 — Si-containing organic** (~8–12): silane / organosilicon (Si–H, Si–C activation; radical
  + closed-shell). Ref: CCSD(T) closed-shell, MR open-shell.

Manifest entry carries `rxn_id, mapped_smiles, charge, multiplicity, tags, ref_method,
ref_barrier_kcal, ref_active_space`. **Every MR reference records the active space actually used**
— barriers are meaningless without it.

---

## 6. MR reference & escalation (`mr/`) — M3 (specified)

CASSCF + **NEVPT2** (PySCF `mcscf`/`mrpt`); **DMRG** (`block2`/`dmrgscf`) for large active spaces.
Active-space selection: automated first pass via **AVAS** (`pyscf.mcscf.avas`) around the
reactive/radical atoms; always expose and record `(n_elec, n_orb)`; manual override provided.
Role: (a) ground-truth barriers for S1/S2 (Q2); (b) escalation target when the gate fires. Never
emit an MR number without its active space; report barrier-vs-active-space stability where
feasible.

---

## 7. Gate experiment (`gate/`) — M4, the core deliverable (specified)

Cheap diagnostics (all from the SR calc, no MR): **FOD** (finite-T DFT, headline candidate),
**⟨S²⟩** spin contamination, **KS HOMO–LUMO gap**, **natural-orbital occupations**, optional
**T1/D1** (if CCSD affordable), optional **%reference weight** from a tiny CASCI.
Ground truth `SR_unreliable := |ΔE‡_SR − ΔE‡_MR| > τ`, τ default 2–3 kcal/mol (report
sensitivity). Experiment: compute diagnostics at validated TS + reactant; label each reaction;
per diagnostic (and small logistic combos) report precision/recall/ROC-AUC + confusion matrix at
the chosen threshold; report escalation rate + cost trade-off (cheap-everywhere + MR-on-flag vs
MR-everywhere). Headline: whether any cheap diagnostic (or combination) is a reliable gate for
our chemistry (**high recall** preferred — a miss ships a wrong barrier, a false alarm just wastes
an MR calc).

---

## 8. Metrics & report (`report/`) — per milestone

Q1 TS success rate per subset; Q2 SR-vs-MR barrier error (MAE + distribution, S0/S1/S2); Q3
per-diagnostic precision/recall/ROC-AUC + confusion matrix + escalation rate + cost trade-off; Si
check on S2. `results.md` (headline = gate ROC/table), `results.csv` (per-reaction barriers,
diagnostics, labels, timings, active spaces), plots (ROC, SR-error-vs-diagnostic). Record
engine/versions, RI on, functional/basis, and every MR active space.

---

## 9. Testing (pytest, CPU-only CI; GPU manual)

**M1 tests:**
- Unit: `multiplicity_from_parity` incl. 35 e⁻ fixture → doublet; **odd ⇒ never RKS** (INV-1);
  Si species builds with a Si-covering basis and returns finite energy; robustness-ladder
  escalation logic on synthetic non-convergence; RI on by default in `MethodConfig`.
- Integration (CPU PySCF, small basis, fast): CH₄+CH₃S• fixture single-point converges under
  **UKS/mult=2 with RI**, returns energy + gradient + ⟨S²⟩; a Si molecule (SiH₄ or methylsilane)
  converges. GPU4PySCF path exercised manually on the Blackwell box.
- Property: golden energy for the fixture (small basis) guards drift; non-convergence is flagged,
  never masked.

**Later milestones** add: multiplicity/odd-RKS reused; diagnostics on toy inputs (FOD/⟨S²⟩/gap/
NO-occ known values); gate math (precision/recall/ROC-AUC + τ-sweep on synthetic labels);
active-space recorder refuses to emit an MR barrier without `(n_elec,n_orb)`; end-to-end fixture
TS (one imag freq + IRC match) + SR & MR barrier on a tiny active space.

---

## 10. Dependencies

`uv`, Python 3.12. Base: `pyscf`, `numpy`, `scipy`, `rdkit`, `pyyaml`. Real GPU:
`gpu4pyscf-cuda12x` (+ `cupy-cuda12x[ctk]`, as pinned in the diagnosis). Later: `pyscf-forge`/
`mrpt` (NEVPT2), `block2`+`dmrgscf` (DMRG), `scikit-learn` (ROC/logistic), `matplotlib`; optional
`xtb` (CI prescreen). Pin + record versions and active spaces per run.

---

## 11. Milestones & acceptance

- **M1 — engine + Si + RI/robustness (THIS cycle).** `method/` on GPU4PySCF, RI default, UKS,
  SCF-robustness ladder, Si validated; `io` parity rule (INV-1). *Accept:* fixture single-point
  converges under UKS/mult2/RI on CPU CI (+ manual GPU); a Si molecule converges; INV-1
  unit-tested; non-convergence flagged, never masked.
- **M2 — pipeline + validation.** `io`/`geom` (INV-2/3/4), Hessian/freq, NEB-TS + OptTS + IRC,
  validation gate (INV-5). *Accept:* CH₄+CH₃S• yields a validated TS; S0 controls succeed.
- **M3 — MR references.** CASSCF/NEVPT2 (+DMRG hook) + AVAS; ground-truth barriers for S1/S2 with
  recorded active spaces. *Accept:* MR barrier for the fixture with its active space + stability note.
- **M4 — gate experiment.** diagnostics + labeling + ROC/precision/recall + report. *Accept:*
  `results.md` shows the gate ROC/table across S0∪S1∪S2 + escalation-rate + cost trade-off.
- **M5 — write-up.** Q1/Q2/Q3 answered with numbers + honest caveats.

**Definition of done (project):** the report answers **Q3** for gas-phase organic (incl. Si)
reactions — whether a cheap diagnostic (or small combination) reliably flags SR-DFT failure
(recall/precision/AUC over ≥ ~30 reactions across S0/S1/S2), quantifies SR-vs-MR barrier error
(Q2), and confirms validated TSs incl. the sulfur-radical fixture (Q1). CI green.

---

## 12. Risks & honest caveats (encode as docs)

1. **MR reference quality = active-space quality.** Q2/Q3 ground truth is only as good as the
   active spaces; record them, report barrier-vs-active-space stability, treat marginal cases as
   such. A shaky reference makes the gate ROC meaningless — guard this. **This is why M3 cannot be
   auto-generated in a code pass.**
2. **Small dataset ⇒ scoped conclusions.** ~30 reactions is indicative, not definitive; the gate
   thresholds are for *this* chemistry (gas-phase organic incl. Si), not universal.
3. **SCF non-convergence on radicals is expected** — flag, never report inflated numbers (the
   diagnosis's closed-shell alkane outliers were the warning shot). M1 addresses this directly.
4. **Si specifics:** verify basis/aux for Si; watch its softer, more polar bonds and any
   convergence differences vs first-row.
5. **Metals out of scope** — a metal center or surface means the wrong engine (separate periodic
   project), not a parameter tweak.
6. **The gate is a safety net, not a proof.** Even a good gate is a heuristic; prefer **high
   recall** (rarely miss a failure) over precision — a false alarm wastes an MR calc, a miss ships
   a wrong barrier.
