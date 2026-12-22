# tests/test_cli_integration.py
from pathlib import Path
from gpu_dft_diagnose.cli import main

def test_full_pipeline_cpu(tmp_path):
    out = tmp_path / "out"
    rc = main(["run", "--config", "configs/ci_smoke.yaml", "--out", str(out)])
    assert rc == 0
    csv = out / "results.csv"
    assert csv.exists()
    rc2 = main(["report", "--csv", str(csv), "--out", str(out)])
    assert rc2 == 0
    md = (out / "results.md").read_text()
    assert "Diagnosis" in md
    assert "Disease" in md


def test_cli_analyze_prints_headline(tmp_path, capsys):
    out = tmp_path / "out"
    rc = main(["run", "--config", "configs/ci_smoke.yaml", "--out", str(out)])
    assert rc == 0
    capsys.readouterr()  # discard "run" stdout
    rc2 = main(["analyze", "--csv", str(out / "results.csv")])
    assert rc2 == 0
    captured = capsys.readouterr()
    assert "Diagnosis" in captured.out
    assert "Disease" in captured.out
