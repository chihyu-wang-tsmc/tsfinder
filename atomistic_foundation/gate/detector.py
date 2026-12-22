"""Strong-correlation gate: detects (never corrects), high recall, transparent signals.

OR-of-symptoms over cheap proxies (FOD, small HOMO-LUMO gap, ⟨S²⟩ spin contamination, fractional-
occupation deviation). Any single symptom over threshold recommends an MR reference. Tuned for
recall, not precision: a false 'MR-needed' wastes a label; a false 'DFT-fine' teaches a wrong
barrier. Thresholds are DEFAULTS, not calibrated decisions (calibration needs a labeled MR set).

The ⟨S²⟩ signal is the CONTAMINATION ⟨S²⟩ − S(S+1), not raw ⟨S²⟩: a clean doublet radical has
⟨S²⟩ ≈ 0.75 = S(S+1), which is correct, not a symptom — only the deviation above the ideal signals
spin contamination / multireference character. Pass `ideal_s2 = ideal_s_squared(species.mult)`.

HONEST LIMITATION (deferred to the calibration milestone): FOD from finite-T smearing over-reads
on open-shell frontier orbitals — a clean single-reference radical still has a half-filled level at
the Fermi surface, so `max_fod`/`max_no_occ_dev` fire on essentially every open shell. Fixing the
⟨S²⟩ signal (here) removes the spurious spin firing, but a clean radical may still be flagged via
FOD until FOD-vs-real-MR is calibrated against a labeled MR set. That is by-design high recall, but
it means the gate is NOT yet precise on radicals — do not read a radical's MR flag as 'is MR'.
"""
from __future__ import annotations
from dataclasses import dataclass


def ideal_s_squared(mult: int) -> float:
    """Ideal ⟨S²⟩ = S(S+1) for spin S = (mult-1)/2 (the value a clean, uncontaminated state has)."""
    s = (mult - 1) / 2.0
    return s * (s + 1.0)


@dataclass(frozen=True)
class GateThresholds:
    s2: float = 0.1                # ⟨S²⟩ CONTAMINATION (⟨S²⟩ − S(S+1)) above this
    homo_lumo_gap: float = 0.037   # Hartree (~1 eV); below this => small-gap warning
    max_fod: float = 0.1           # per-atom FOD above this
    max_no_occ_dev: float = 0.1    # fractional-occupation deviation above this


DEFAULT_THRESHOLDS = GateThresholds()


@dataclass(frozen=True)
class GateVerdict:
    mr_recommended: bool
    signals: dict
    reason: str


def assess(scf_result, l3_features, ideal_s2: float = 0.0,
           thresholds: GateThresholds = DEFAULT_THRESHOLDS) -> GateVerdict:
    """Assess strong-correlation symptoms. `ideal_s2` is S(S+1) for the species' multiplicity
    (use `ideal_s_squared(mult)`); the s2 signal is the contamination above it. Default 0.0 is
    correct for closed shell (ideal ⟨S²⟩ = 0)."""
    import numpy as np
    l3 = np.asarray(l3_features, dtype=float)
    s2_contamination = max(0.0, float(getattr(scf_result, "s_squared", 0.0)) - ideal_s2)
    signals = {
        "s2_contamination": s2_contamination,
        "homo_lumo_gap": float(getattr(scf_result, "homo_lumo_gap", 0.0)),
        "max_fod": float(np.max(l3[:, 0])) if l3.size else 0.0,
        "max_no_occ_dev": float(np.max(l3[:, 2])) if l3.size else 0.0,
    }
    fired = []
    if signals["s2_contamination"] > thresholds.s2:
        fired.append("s2_contamination")
    if 0.0 < signals["homo_lumo_gap"] < thresholds.homo_lumo_gap:
        fired.append("small_homo_lumo_gap")
    if signals["max_fod"] > thresholds.max_fod:
        fired.append("fod")
    if signals["max_no_occ_dev"] > thresholds.max_no_occ_dev:
        fired.append("no_occ_dev")
    reason = "MR recommended: " + ", ".join(fired) if fired else "DFT trustworthy (no symptom fired)"
    return GateVerdict(mr_recommended=bool(fired), signals=signals, reason=reason)
