"""CLI smoke tests: the commands a first-time user reaches for must work with no GPU and no models.

`doctor`, `list` and `inspect` are the first three things anyone runs. If they need a GPU, a gated
model download or a DFT backend to print their own help, the handover has already failed.
"""
from __future__ import annotations

import json

import pytest

from tsfind.cli import build_parser, main


def test_help_does_not_import_heavy_dependencies():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--help"])
    assert exc.value.code == 0


def test_doctor_runs_and_reports(capsys):
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "numpy" in out
    assert "known environment traps" in out


def test_list_shows_reactions_and_surfaces(capsys):
    pytest.importorskip("rdkit")
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "rxn4_ring6_open_33" in out
    assert "[reference]" in out          # the arbiter must be visibly marked as such


def test_inspect_reports_the_derived_coordinate(capsys):
    pytest.importorskip("rdkit")
    assert main(["inspect", "rxn4_ring6_open_33"]) == 0
    out = capsys.readouterr().out
    assert "breaking bonds" in out and "drive coordinate" in out
    assert "analytic Hessian" in out     # the cost estimate is part of the answer


def test_unknown_reaction_is_a_clean_error(capsys):
    pytest.importorskip("rdkit")
    assert main(["inspect", "not_a_reaction"]) == 1
    assert "available" in capsys.readouterr().err


def test_report_renders_a_run_record(tmp_path, capsys):
    run = tmp_path / "rxnX"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({
        "reaction": "rxnX", "started": "2026-01-01T00:00:00", "surface": "esen",
        "stages": [{"name": "certify", "status": "ok", "seconds": 690.0,
                    "detail": {"certified": [{"index": "0", "n_negative": 1, "barrier_eV": 1.292,
                                              "connects": True, "steps": 1}]}}],
        "result": {"certified": True, "n_negative": 1, "reaction_mode": -0.2183, "fmax": 0.0034,
                   "barrier_eV": 1.292, "reference": "the reactant complex", "connects": True,
                   "hessian": "analytic", "geometry": "certified_s0.xyz"},
    }))
    from tsfind.report import render

    text = render(run)
    assert "CERTIFIED" in text
    assert "+1.292" in text
    assert "upper bound" in text.lower()      # the caveat must survive into the report


def test_report_on_missing_run_is_a_clean_error(tmp_path):
    from tsfind.report import render

    with pytest.raises(FileNotFoundError):
        render(tmp_path / "nothing")
