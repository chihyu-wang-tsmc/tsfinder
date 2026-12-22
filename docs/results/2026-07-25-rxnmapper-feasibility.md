# RXNMapper on Si chemistry: 4/4 vendor mappings recovered (with deterministic H completion)

**Date:** 2026-07-25 · Test scripts: `data/vendor_reactions/rxnmapper_test*.py`

**Question:** can the pipeline's one manual input — the atom mapping — be automated for silicon
chemistry, where RXNMapper (trained on USPTO organic patents) is out-of-distribution?

**Method:** strip the vendor's four ground-truth mappings, re-map with RXNMapper, and compare the
derived bond-change sets. Round 1 scored 0/4 — an artefact of the test itself: canonical SMILES
holds hydrogens implicitly, so RXNMapper cannot map the migrating H *by construction*. The fair
score decomposes:

- **heavy-atom bond changes: 4/4 correct** (break C–Si / Cl–Si, form O–Si — exactly the vendor's);
- **H transfer: recovered deterministically** from per-heavy-atom H-count deltas between sides
  (the O that loses an H is the donor; the C/Cl that gains one is the acceptor);
- **full bond-change sets: 4/4.**

**Caveats, binding:** confidence scores are 0.02–0.05 — the model is right but *knows* it is OOD;
n=4 within one reaction class. Production use requires the pipeline's existing downstream gates
(endpoint acceptance, all-bonds-intermediate diagnostic, IRC) as the safety net — a wrong mapping
fails cheaply at the endpoint stage, not expensively at certification.

**What it changes:** the DFT pipeline can now start from *unmapped* reaction SMILES (vendor writes
plain chemistry; mapping, endpoints, drive, refine, certification all automatic). It also unlocks
large mapped datasets (GFN2-RXN class) as a label source if the ML scale-up path is taken.
