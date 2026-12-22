# Design — `atomistic-foundation` pipeline wiring (M0 → data-ready)

Python 3.12, `uv`, same repo (`atomistic_foundation/` package, reusing `ts_finder`).
Follows M0 (merged to `master` at `3276c1c`). Scoped, bounded increment — NOT the M1 data campaign.

> **Build scope of THIS cycle:** the connective tissue M0 deferred — two adapters + a small,
> tested end-to-end dataset builder — so the pipeline can actually emit a dataset. The large
> ~50–100k GPU data-synthesis campaign (design SPEC v3 §3, "M1") stays deferred; this is its
> tested prerequisite, runnable on CPU in CI.

---

## 0. Why

The M0 final review found the pipeline is three tested-in-isolation components — `sampler`,
`labeler`, `record` — with **no wiring between them and no path from a labeled `Record` into the
model**. Specifically:

- `sample_geometries` emits `SampledGeom(atoms, origin)` which carries **no charge/mult**, but
  `dft_label`/`mr_label` require a `Species` (charge + mult). There is no `SampledGeom→Species`
  adapter, so sampler and labeler cannot compose.
- `Record` stores geometry as `(sym,x,y,z)` tuples + separate feature arrays, while
  `build_batch(symbols, positions, electronic_feat)` wants split arrays. No `Record→batch` adapter,
  so a labeled point cannot feed `PESModel`.

Until these exist, "the pipeline" cannot generate a single dataset point end-to-end. This cycle
closes that, with honest handling of the labeling failures that non-equilibrium sampling will
inevitably produce.

---

## 1. Components

### `atomistic_foundation/pipeline/adapters.py`
- `species_from_sampled(seed: Species, sampled: SampledGeom) -> Species` — a sampled geometry is a
  **coordinate variant of the same chemical species**, so it inherits the seed's `charge` and
  `mult`; only the atom coordinates change. Parity (INV-1) is preserved by construction because
  atoms + charge are unchanged, so `Species.__post_init__` validation passes for free. Guards that
  the element symbols match the seed (a sampler must not change elements).
- `record_to_batch(record: Record) -> Batch` — split `record.atoms` into `symbols` +
  `positions (n,3)` and pass with `record.electronic_feat (n,3)` to `build_batch`. Closes the
  pipeline→model loop. Pure, no torch grad needed at call time.

### `atomistic_foundation/pipeline/dataset.py`
- `DatasetResult` — frozen dataclass: `records: tuple[Record, ...]`, `skipped: tuple[tuple[str, str], ...]`
  (each `(origin, reason)`). Surfaces labeling failures instead of hiding them.
- `build_dataset(seed, cfg, backend, n_perturb=3, n_scan=3, seed_rng=0, tags=()) -> DatasetResult`
  — `sample_geometries(seed, …)` → for each geom, `species_from_sampled` then `dft_label`,
  collecting successful `Record`s; a geometry whose SCF does not converge (`dft_label` raises
  `RuntimeError`) is **recorded in `skipped`, not dropped silently**. Deterministic for a fixed
  `seed_rng` (sampler is seeded; labeling is deterministic). Origin tag from the sampler flows into
  each `Record.origin`.

**Reuse:** `ts_finder.io.species.Species`, `ts_finder.method` (via `labeler.dft_label`),
`sampler.sample_geometries`, `record`, `pes_model.build_batch`. No new QM or model code.

---

## 2. Honest-reporting rules (binding)

- `build_dataset` MUST NOT silently drop a geometry: every non-converged label is recorded in
  `skipped` with its origin and the raising error's message. A dataset that reports 6 points when
  it tried 7 misrepresents coverage.
- No fabricated labels: `Record`s come only from a genuinely converged `dft_label` (which already
  raises on non-convergence — this cycle must not weaken that).
- `species_from_sampled` must not silently coerce an element mismatch — raise if the sampled atoms'
  elements differ from the seed's.

---

## 3. Tests (pytest; CPU-only, no GPU required)

**Adapters (`test_adapters.py`, pure/fast):**
- `species_from_sampled` preserves charge, mult, and element order; sets coordinates from the
  sampled geom; a doublet radical seed (odd electrons) yields a valid doublet Species (INV-1 holds).
- `species_from_sampled` raises when the sampled atoms' elements differ from the seed's.
- `record_to_batch` produces a `Batch` that `PESModel().energy(batch)` consumes to a finite scalar
  (round-trip: labeled-shape Record → batch → model runs).

**Dataset builder (`test_dataset.py`):**
- Integration (real CPU PySCF, tiny H₂, sto-3g/pbe, RI): `build_dataset` returns a `DatasetResult`
  whose `records` are ≥1, each with finite `energy`, `forces` shape `(n,3)`, and
  `forces == -gradient` sign (inherited from `dft_label`); origins include `"equilibrium"`.
- Determinism: two `build_dataset` calls with the same `seed_rng` produce identical energies.
- Skip-accounting (honest failure): a construction that forces a non-converged label (e.g. a
  `MethodConfig` with `max_cycle=1` on a perturbed geometry, or a monkeypatched labeler that raises
  for one origin) lands that geometry in `skipped` with its origin+reason, and `records` excludes
  it — `len(records) + len(skipped) == n_attempted`.

---

## 4. Milestone & acceptance

**Accept:** adapters compose sampler→labeler→record and record→model (round-trip test passes);
`build_dataset` emits a real CPU-DFT dataset end-to-end, is deterministic, and accounts for every
attempted geometry (records + skipped = attempts, no silent drops). CI green on CPU.

**Out of scope (deferred, unchanged):** the ~50–100k data campaign; real FOD/⟨S²⟩/NO-occupation
L3 features (still zero-filled — a later features pass); MR dataset generation at scale; GPU
labeling (works via `backend`, but CI uses CPU); the SPEC-v2 gate + MR engine; M2's CH₄+CH₃S• TS
(the reliable-TS-pipeline blocker — tracked separately on `feat/ts-finder-m2`).

---

## 5. Risks & caveats

- L3 features remain zero-filled: a `record_to_batch` round-trip exercises the *plumbing*, not real
  electronic descriptors. The batch is shape-correct; the features are not yet physical. Documented
  M0 deferral, restated here so the round-trip test is not mistaken for feature validation.
- `build_dataset` on non-equilibrium geometries will genuinely fail to converge sometimes — that is
  expected and is exactly why `skipped` exists; a green test suite depends on the tiny fixture
  converging at equilibrium, not on every perturbation converging.
- Unit mismatch (forces Ha/Bohr, positions Å) is inherited from `Record`/M0 and unaddressed here —
  a training-time normalization concern (design SPEC v3), not a wiring concern.
