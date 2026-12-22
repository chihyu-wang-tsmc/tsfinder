# research/ — the scripts behind every number in `docs/results/`

Archived 2026-08-17 from the gitignored `.scratch/` working tree, because the result documents and
the paper cite these files as their sources and a source that can be deleted by a cleanup is not a
source. **These are frozen evidence, not maintained code** — the maintained pipeline is the
`tsfind/` package, which packages what these scripts pioneered. Paths inside the scripts still say
`.scratch/…`; they are kept verbatim so they match what the result documents describe.

| where | what |
|---|---|
| `study/p0…p8*.py` | the pre-registered Δ-learning study (spec: `docs/superpowers/specs/2026-08-04-delta-learning-study-design.md`): mining, labelling, training, the gate evaluations, the warm-band diagnostic, the continuation-search fix, the leave-one-out folds, the rxn 5 IRC adjudication |
| `study/p9*.py` | the conformer-ensemble stage on the NN surface, incl. the Hessian-noise diagnostic (`p9d`) that showed the Δ-correction destroys curvature |
| `study/p10*.py` | the conformer-ranking probe that found half the ranking error is geometry, and compared AIMNet2 / GFN2-xTB / OMol25 surfaces |
| `study/p11*.py` | the full pipeline on the OMol25 surface (`esen_pes.py` is the 40-line adapter) |
| `study/p12_rxn6_adjudicate.py` | the eigenvector test that settled the rxn 6 connectivity dispute |
| `study/p13/p14*.py` | fresh re-certification + harmonic frequencies, and the Gaussian-package exporter |
| `permrmsd.py` | permutation-invariant RMSD (Hungarian-within-element ⊗ Kabsch) |
| `zero_close.py`, `mono_conf.py`, `minima_cert.py`, `penta_cert.py` | the certification audit: reference zeros, monomer conformers, intermediate certification |
| `rits/audit_567.py`, `rits/champions.py` | the classical (all-DFT) conformer-ensemble audit and champion IRC verification |
| `rxn7v/run.py`, `rxn7v/finish.py` | the production DFT drive whose protocol every NN drive copies verbatim |
| `rxn6/hsweep_irc.py`, `rxn6/place_diag.py`, `rits/rxn6_link.py` | rxn 6's h-sweep/IRC and the linkage checks behind the 2026-07-31 correction |
| `*.log`, `p13_freqs.json` | the small cited evidence files (the classical audit timings, the Hessian-noise measurements, the shipped frequencies) |

Large artefacts cited by the docs stay out of git: RitS weights/data (`.scratch/rits/`, ~14 GB) are
re-downloadable from `github.com/isayevlab/RitS`; training checkpoints under `.scratch/study/*.pt`
are reproducible from the scripts above. Everything a *shipped number* rests on — certified
geometries, endpoints, TS samples — was already tracked under `docs/results/data/` and `data/`.
