# Design — SOSCF (newton) rung for the SCF robustness ladder

Python 3.12, `uv`, same repo. Follows the SiH4 honest-partial result (master `745c6eb`+). **Adds a
final `soscf` rung to the SCF robustness ladder: second-order SCF (`mf.newton()`), the standard tool
for oscillating/near-degenerate cases. Rescues the grounded SiH4 three-center failure in ~6 s where
the current ladder burns ~300 s and fails.**

> **Why (grounded, not speculative):** the SiH4→SiH2+H2 active-learning round could not label 8/18
> geometries (ladder exhausted). Grounding on the hardest point (H2 at 2.0 Å from SiH2, the
> insertion's avoided-crossing region): cold SCF fails at BOTH sto-3g and def2-svp; dm warm-start
> from converged neighbors fails too (DIIS oscillates between two states, −291.4028 / −291.3805);
> **`mf.newton()` converges in 5.6 s** to a solution that passes internal stability analysis
> (non-aufbau, HOMO>LUMO — a genuine near-degeneracy; smeared SCF shows fractional occupation 1.72,
> confirming this is the strong-correlation region L3/fod was designed to flag).
> `nuc_grad_method()` works directly on the SOSCF object (probed: (5,3) gradient, 5.3 s), so the
> gradient path needs no special handling. NOTE: do NOT relay the newton dm into a plain SCF — the
> solution is non-aufbau, and aufbau reoccupation would flip it back into oscillation.

## Components

### `ts_finder/method/robustness.py`
- `Strategy` gains `soscf: bool = False` (defaulted field appended LAST — existing positional
  constructions keep working).
- `build_ladder` appends `Strategy("soscf", g, 0.0, 0.0, False, None, soscf=True)` as the FINAL rung
  (after `project` when present). Rationale: conservative — cases that converge earlier see zero
  behavior change; the only new cost is one ~6 s attempt appended to already-failing walks (~300 s).

### `ts_finder/method/backends.py` — `_attempt_mf`
- After DF/max_cycle/shift/damp/init_guess setup: `if strategy.soscf: mf = mf.newton()`, then
  `kernel()` as usual. The SOSCF mf flows unchanged through `attempt_scf` (e_tot/converged/
  spin_square/homo-lumo all supported) and through `gradient._converged_mf` (grounded).

### Tests
- **Fast:** ladder composition — final rung is `soscf` with `soscf=True`, present with and without
  `try_project`; earlier rungs unchanged (`soscf=False`); `Strategy` old-style positional
  construction still works (field default).
- **Slow (`@pytest.mark.slow`):** the grounded regression — the SiH4 three-center d=2.0 geometry
  (hard-coded literals) at pbe/def2-svp: `run_scf` converges with `escalations[-1] == "soscf"`, and
  `energy_and_gradient` returns finite values (the labeling path that failed 8/18 now succeeds).

## Honest-reporting rules (binding)
- The rung reports its real convergence — never masks. A geometry failing even soscf still returns
  `converged=False` honestly.
- The soscf rescue happens exactly where the closed-shell L3=0 assumption is questionable
  (fractional occupation 1.72 grounded). This module does NOT fix that; it makes the label
  *obtainable*. The result doc records that soscf-rescued labels carry extra model error — flagging
  them (fod tagging) is deferred, explicitly.

## Acceptance
Ladder ends with a working soscf rung; grounded d=2.0 geometry converges through `run_scf` AND
`energy_and_gradient` at def2-svp; fast composition tests in default CI; existing suite green.

## Out of scope
UKS/broken-symmetry treatment of the strong-correlation region; automatic fod tagging of rescued
labels; dm warm-start caching (probed: does not rescue the hard point; pure-speed benefit deferred);
reordering the ladder.
