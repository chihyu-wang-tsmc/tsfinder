# tsfind — user guide

The base pipeline: it finds transition states for organosilicon reactions and, more importantly,
**certifies them**. A learned potential does the exploring and claims nothing; a DFT Hessian decides
what is true.

Everything below has been run on the four reference reactions bundled with the repo. Numbers quoted
are measured, not estimated, and each traces to a dated document under `results/`. For the
stage-by-stage contract — what each stage takes and emits, and how to swap one implementation — see
`STAGES.md`.

---

## 1. Ten minutes to a result

```bash
uv run --extra dev --extra gpu --extra embed python -m tsfind.cli doctor    # what works here
uv run --extra dev --extra gpu --extra embed python -m tsfind.cli list      # what is bundled
```

Then certify a geometry you already have — this needs no pipeline, no endpoints, nothing:

```bash
python -m tsfind.cli verify my_transition_state.xyz
```

```
  n_negative      : 1
  fmax            : 0.00320
  lowest modes    : [-0.21315 -0.00045  0.00043  0.00211]
  Hessian source  : analytic
  verdict         : TRANSITION STATE
```

`verify` is the single most useful command here and works on geometries from any source. It answers
the only question that decides whether a number can ship: **how many negative Hessian eigenvalues**.
Exit code is 0 for a transition state or a minimum, 2 for anything else.

---

## 2. Why `verify` matters more than the speed

The first version of this project's report described four reactions as proceeding stepwise through a
pentacoordinate silicate intermediate. Every one of those intermediates had been accepted on a
**converged force** — the standard practice. When each was finally given a Hessian:

| intermediate | `n_negative` | freely relaxed at `fmax_tol = 0.0015` |
|---|---|---|
| rxn 6, O–Si adduct | 1 | slides 3.59 Å, releases 1.01 eV |
| rxn 5, pentacoordinate Si | 2 | slides 5.38 Å, releases 1.14 eV |
| rxn 7, pentacoordinate Si | 2 | slides 3.32 Å, releases 0.84 eV |
| rxn 4, contact pair | 3 | slides 2.19 Å, releases 0.52 eV |

**Four of four were not minima.** All four mechanisms were retracted; every certified *saddle*
survived unchanged, because saddles had always been certified and intermediates never had.

**Two of them came back, with a Hessian this time.** On 2026-12-31 rxn 7 (`rxn4` today) turned out to
have a five-coordinate intermediate after all: no negative mode, on two grids and at two levels of
theory. The structure in the table had stopped 0.162 eV above it, outside its well
(`results/2026-12-31-rxn4-goes-in-two-steps.md`). On 2027-01-02 rxn 6 (`rxn3` today) turned out to have
one as well, on a lower way than any tried before (`results/2027-01-02-rxn3-goes-in-two-steps.md`). A
structure that fails the test is not a species. That does not show that there is none elsewhere.

The lesson is mechanical, not philosophical: **force convergence is not stationarity.** On a 26–33
atom system with soft torsions, `fmax < 0.006` is satisfied 0.8–1.1 eV above the floor of a shallow
valley. A tighter force threshold does not fix this; only a Hessian does.

`tsfind verify` is that check, packaged.

---

## 3. The pipeline

Three commands, deliberately three **processes** — torch (learned surfaces) and cupy (the DFT
backend) cannot share one, and the two halves often need different environments.

```bash
python -m tsfind.cli endpoints <reaction>   # reference level: build/validate the endpoints
python -m tsfind.cli search    <reaction>   # learned surface: drive + ensemble, zero DFT
python -m tsfind.cli certify   <reaction>   # reference level: acceptance, Hessian, IRC, barrier
python -m tsfind.cli run       <reaction>   # all three in order, as subprocesses
```

`run` accepts `--nn-cmd` / `--dft-cmd` when the two halves live in different environments:

```bash
python -m tsfind.cli run rxn4_ring6_open_33 \
  --nn-cmd "uv run --extra dev --extra gpu --with fairchem-core python -m tsfind.cli"
```

Everything is checkpointed into `runs/<reaction>/`. An interrupted stage resumes; a finished stage
costs nothing to re-run. `python -m tsfind.cli report runs/<reaction>` renders a markdown summary.

### What each stage does

(Conceptually this is six stages — generation, refinement, screening and ranking all live inside
`search` — see `docs/STAGES.md` for the per-stage contract and how to swap one implementation.)

**`endpoints`** — fragments embedded separately (a multi-fragment SMILES embedded as one conformer
relaxes the fragments into each other), each relaxed to `fmax 0.005`, assembled by the atom map, and
accepted only if the binding energy lands in (−0.6, +0.05) eV. Certified endpoints are bundled for
the four vendor reactions, so this stage is free unless you pass `--build`.

**`search`** — two independent routes to a transition state, both on the learned surface:

* *drive*: a restrained continuation. 13 points, K = 8, each relaxed **from the previous relaxed
  point**. That chaining is what keeps the walk inside the physical valley — see §5.
* *ensemble*: refine every candidate geometry, screen each on **connectivity**, rank the survivors.

**`certify`** — refine on DFT (1–2 steps from a learned-surface landing), analytic Hessian with
`grid_response=True`, `n_negative` verdict, IRC on relaxed landings, barrier.

---

## 4. What the pipeline costs

Measured on one RTX PRO 6000, reaction 7 (33 atoms), end to end:

| stage | learned surface | DFT | 
|---|---|---|
| drive | 59 s | 3 SCF solves, 698 s |
| ensemble | 196 s | 2 SCF solves, 691 s |
| **total** | **255 s** | **5 SCF solves, 1 389 s** |

**≈0.46 GPU-hours against ≈21 GPU-hours all-DFT — about 47×**, at an unchanged certification
standard, on a learned surface that was never trained on this project's data.

For scale: 4 605 energy/force evaluations moved from DFT to the learned surface; 5 stayed on DFT.

### Validated on all four batch-1 reactions

`tsfind run <reaction>`, bundled endpoints, eSEN search surface, DFT acceptance. All four were
re-certified on 2026-08-31 at the current standard, wB97X-D3(BJ)/6-311+G(d,p) — the pipeline's
stages 1–4 are level-free, so only the references and the certification were redone
(`results/2026-08-31-recertification-at-vendor-level.md`, 7.3 GPU-hours). `rxn3` was corrected on
2026-12-28 (`results/2026-12-28-rxn3-s0-is-the-transition-state.md`) and again on 2027-01-02, after a
wider search over all four reactions (`results/2027-01-02-rxn3-goes-in-two-steps.md`). Since 2026-12-30
all four transition states and their reactants are relaxed to fmax 0.0005 Ha/Å, ten times tighter than
the pipeline does it (`results/2026-12-30-four-champions-at-one-tolerance.md`). These are the reference
values:

| reaction | champion | `n_negative` | imag (cm⁻¹) | barrier vs separated | vs complex | IRC |
|---|---|---|---|---|---|---|
| `rxn1_acyclic_26` | s0 | 1 | −1233 | **+1.049 eV** | +1.755 | connects |
| `rxn2_ring4_open_27` | s2 | 1 | −517 | **+0.465 eV** | +1.156 | connects |
| `rxn3_ring6_elim_33` | **first of two tops** | 1 | −66 | **−0.140 eV** | +0.621 | connects, in two steps |
| `rxn4_ring6_open_33` | s0 | 1 | −871 | **+0.936 eV** | +1.543 | connects, in two steps |

A run of your own stops earlier and gives slightly different numbers. On 08-31 the pipeline gave
+1.085, +0.486 and +0.944 eV vs separated reactants for `rxn1`, `rxn2` and `rxn4`, and +1.664, +0.973
and +1.380 eV vs the complex. The complex is the softer of the two references, so it moves more. The way
that the table gives for `rxn3` did not come from the bundled five guesses, so a run of your own will not
show it.

`rxn3` and `rxn4` go in two steps, through a silicon with five bonds, and the higher of the two tops is
the barrier. In `rxn4` it is the second one, s0. The first one lies at +0.082 eV vs separated reactants
(`results/2026-12-31-rxn4-goes-in-two-steps.md`). In `rxn3` it is the first one, and the second one lies
at −0.206 eV (`results/2027-01-02-rxn3-goes-in-two-steps.md`).

Machine-readable, with geometries: `deliverable/vendor-level-wb97x/expected_values.json`. The vendor
independently reproduced three of the four at their own level. The `rxn3` geometry in that folder is s0,
0.047 eV above the transition state in the table. The coordinates of the lower one could not be copied off
the machine that computed them.

**The fourth, `rxn3_ring6_elim_33`, is the reaction worth understanding, because this project got
it wrong twice.** Until 2026-12-28 this guide named s4, at +0.339 eV, and said that the lower saddle s0
connects nothing. s0 does connect. The check of 08-31 had stopped relaxing s0's two landings at
fmax 0.006 Ha/Å, while both were still on a slope, and read them as the reactant side. Relaxed to
0.002, one reaches the reactant and the other the product. The two saddles were not at the top yet
either: relaxed to 0.0005, s0 lies **0.361 eV below** s4. s4 is a real transition state of the same
reaction, only a higher one.

s0 was not the lowest either. It had been picked from five guesses. 45 more per reaction left the other
three champions where they were and led to a lower way for this one, in two steps. Its highest point lies
0.047 eV below s0 and has the same four bonds: at both the oxygen is binding the silicon, and the proton
has not moved yet.

Its barrier against separated reactants is negative because the two molecules bind by 0.760 eV
before they react. The climb that has to be made is the one out of the complex, **+0.621 eV**. The
vendor's own optimisation "converged to the wrong place". Their geometry is not on record here, so
where it ended is open. If it ended at s0, it was a real transition state, and close to the lowest one.

Barriers at the former B3LYP-D3(BJ)/def2-TZVP level ran 0.29–0.47 eV higher at the same tolerance,
all four in the same direction (for `rxn3`, comparing s4 with s4) — a level difference, not a
per-reaction disagreement. Do not mix the two sets.

### The reference end-to-end run

`tsfind run rxn4_ring6_open_33`, from the bundled endpoints, three processes. The stage pattern —
seconds on the learned surface, the whole cost in certification — is what transfers; the seconds
below were measured at the former level on one RTX PRO 6000 and are indicative only:

| stage | where | time | outcome |
|---|---|---|---|
| drive | learned surface | 58 s | four-centre diagnostic PASS, seed refined |
| ensemble | learned surface | 132 s | 5/5 candidates connect, ranked |
| certify | DFT | 1 365 s | 4 SCF solves, 2 geometries certified |

Its certified champion at the current standard is s0, **+0.944 eV** vs separated reactants
(+1.380 vs the reactant complex) at the tolerance the run uses. Relaxed to the end it is +0.936 and
+1.543 eV.

Note what the error band did on that run: it certified **two** candidates, and their certified
barriers turned out to differ by 0.034 eV — inside the surface's own ranking error. The leader
being correct is therefore *demonstrated*, not assumed. Certifying only the leader would have
rested on a 0.005 eV margin.

---

## 5. The four things that are easy to get wrong

Each of these cost this project real time, and each is now enforced or checked in code.

**Drive the right coordinate.** Not "always restrain the breaking bonds". A floppy *acyclic*
substrate fakes progress by compressing the two molecules together, so every changing bond must be
restrained. A *ring* substrate given restrained ring bonds tears the ring open without the other
reagent participating, so ring bonds stay free. `tsfind` derives this from the SMILES
(`--policy auto`); override with `--policy all|forming`. There is also a free diagnostic printed
before any refinement is paid for: at a genuine four-centre guess **every** changing bond sits at an
intermediate length.

**Do not use a band method on a learned surface.** Measured: a warm band threaded through the *true*
transition state reproduced the real channel to 0.02 eV and still failed, because the interpolated
half carried a **+14.5 eV phantom wall** where the network was extrapolating. A climbing-image
method maximises over the whole band, so one phantom anywhere beats the real saddle. The
continuation drive never queries those regions.

**Never let a learned surface count eigenvalues.** At geometries a DFT Hessian calls index 1, the
learned surfaces report 4–12 negative modes. The mechanism is known: a correction trained on
energies and forces has no second-derivative supervision, and finite differences read its gradient
roughness — the Hessian is step-size dependent by 100×. The *dominant eigenvector* is reliable on
every surface tested, which is why mode-following refinement works and eigenvalue counting does not.

**Certify the zero, not just the saddle.** A barrier divides by a reference, and a reference that is
too high *understates* the barrier — the errors add rather than cancel. Two of this project's three
stored reference geometries turned out to be saddles, and one was never saved at all. Also: the
"reactant complex" of two large molecules is a manifold of near-degenerate van der Waals basins
(three certified within 0.044 eV for one reaction), so complex-referenced barriers are not uniquely
defined at the 0.05 eV level. **Prefer separated reactants** for anything shipped.

---

## 6. Known limits — read before trusting a result

| limit | what happens | mitigation in the tool |
|---|---|---|
| **Near-flat reaction mode** | the connectivity screen's displacement direction is noise, and the verdict becomes arbitrary. This is the one failure the Hessian does **not** catch: the wrongly-kept saddle is a real saddle | candidates with \|λ₁\| < 0.05 Ha/Å² are marked `unresolved` and their connectivity is deferred to a DFT IRC rather than screened |
| **Ranking accuracy** | the learned surface's ranking error (0.03–0.05 eV) is the same size as the conformer gaps that decide a champion (0.04–0.2 eV) | `certify` accepts **every** candidate within `--error-band` (default 0.06 eV) of the leader, not just the leader |
| **Out-of-span chemistry** | the drive fails loudly — one holdout's drive topped at a phantom +6.8 eV and refined to `n_negative = 3` | caught by certification at a cost of ~16 solves; the ensemble route is independent of the surface's span and worked on that same reaction |
| **Single conformer** | barriers run 0.20–0.47 eV high across this family | results are labelled `single_conformer_upper_bound` when no candidate set was supplied |
| **Late transition states** (reverse barrier ≈ 0) | 1,1-eliminations were 3/3 failures — the ridge is thinner than the guess accuracy | out of scope; difficulty is predicted by the **reverse barrier**, not system size |
| **Strong correlation** | one system has fractional occupation 1.72, so single-reference DFT labels are questionable | out of scope; needs a higher level of theory, not more search |

---

## 7. Environment

```bash
uv run --extra dev --extra gpu --extra embed python -m tsfind.cli doctor
```

| what | needs |
|---|---|
| reference DFT | `--extra gpu` (gpu4pyscf, cupy) |
| endpoint construction | `--extra embed` (RDKit) |
| OMol25 surfaces (`esen`, `uma`) | `--with fairchem-core`, plus HuggingFace access to `facebook/OMol25` **and** `facebook/UMA` — two separate gated repositories |
| AIMNet2 | `--with aimnet2calc` and a matching `torch-cluster` wheel |
| GFN2-xTB | `--with tblite` |

Two traps `doctor` will remind you about: torch and cupy must not share a process (undefined
`cusolverDnDsygvd_bufferSize`), and a stale CUDA MPS server makes cupy report
`cudaErrorDevicesUnavailable` — clear it with `echo quit | nvidia-cuda-mps-control`.

---

## 8. Surfaces, and how they were compared

All measured on the same task: the force at reaction 7's five certified saddles (at a certified
stationary point the true force is zero, so ‖F‖ **is** the error) and conformer ranking against the
certified DFT order.

| surface | ‖F‖ at certified saddles (Ha/Å) | ranking error | note |
|---|---|---|---|
| `uma` | 0.0079–0.0157 | **0.031 eV** | best ranking measured |
| `esen` | **0.0067–0.0129** | 0.049 eV | best forces; the pipeline default |
| `gfn2` | 0.013–0.019 | 0.139 eV | physics-based, no gating, native Si/Cl |
| `aimnet2` | 0.036–0.053 | 0.269 eV | previous incumbent |
| `dft` | reference | reference | the arbiter |

The surface is a **swappable component** — it has been swapped once already and the replacement was
5× better without any training on this project's data. What does not swap out is the search protocol
and the acceptance discipline; those are where the speedups actually come from.

---

## 9. Layout

```
tsfind/
  cli.py          the commands
  reactions.py    mapped SMILES -> breaking/forming bonds, drive coordinate
  endpoints.py    fragment relax + rigid placement + binding acceptance
  surfaces.py     every PES behind one interface
  drive.py        stage 1: restrained continuation + refinement
  ensemble.py     stage 2: refine all, screen on connectivity, rank
  certify.py      stage 3: the Hessian verdict, IRC, barrier
  run.py          run directories, checkpoints, three-process orchestration
  report.py       markdown rendering
data/
  vendor_reactions/   the four mapped reaction SMILES
  endpoints/          certified endpoints, so a first run is free
  ts_samples/         TS candidate sets for the ensemble stage
research/
  frozen copies of every analysis script the result documents cite (see its README)
deliverable/
  gaussian-verification/     the vendor's cross-check package: geometries, .gjf inputs, expected values
docs/
  GUIDE.md (this file), STAGES.md
  PROJECT-OVERVIEW.md        the full story and every method tested
  PROJECT-OVERVIEW.zh-TW.md  operational version (Traditional Chinese)
  results/                   24 dated result documents; every number above traces to one
  paper/draft.md             the write-up
tests/tsfind/     pins the bond derivation and the connectivity criterion
```

Run the tests with:

```bash
uv run --extra dev --extra gpu --extra embed python -m pytest tests/tsfind -q
```

---

## 10. Three decisions left open

These are deliberately not decided in code, because they are commercial rather than technical:

1. **Which reference the delivered barriers lead with.** Recommendation: separated reactants —
   unique, immune to the basin problem, and the same zero the reaction *energies* already use.
2. **Whether to disclose the two-zeros inconsistency** in the earlier report, where barriers used a
   complex reference while reaction energies used separated reactants; energy diagrams misplace the
   transition states by 0.08-0.23 eV — each reaction's reactant binding energy.
3. **Whether the current precision is sufficient to ship.**
A fourth used to sit here — whether to move reaction 6 (now `rxn3_ring6_elim_33`) from s4 to s0. It
is closed: s0 lies below s4 and connects. The 2026-08-13 adjudication was right about that. The
2026-08-31 verdict, that it connects nothing at the current level, was wrong and was withdrawn on
2026-12-28. On 2027-01-02 a way in two steps turned out to be lower still, by 0.047 eV. The barrier is
now **+0.621 eV** from the reactant complex and **−0.140 eV** against separated reactants. Of the
batch-1 reactions this is the only one where the two references differ in sign, so decision 1 matters
most here. All the verdicts remain on the record in `results/`.
