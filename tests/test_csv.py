# tests/test_csv.py
from gpu_dft_diagnose.runner.records import StageTimings, RunRecord
from gpu_dft_diagnose.report.csv import write_csv, read_rows

def _rec(label, n_bf, total):
    return RunRecord(
        label=label, formula="C2H6", size=1, n_atom=8, n_bf=n_bf, functional="pbe",
        basis="def2-svp", df_on=False, total_wall=total,
        timings=StageTimings(total * 0.6, total * 0.2, total * 0.1, 0.0, total * 0.1),
        scf_iters=8, energy=-79.5, peak_mem_mb=100.0, engine="cpu",
        engine_version="pyscf-2.6", pyscf_version="2.6", gpu_model="none",
        timestamp="t0")

def test_roundtrip(tmp_path):
    p = tmp_path / "results.csv"
    write_csv([_rec("a", 30, 2.0), _rec("b", 60, 4.0)], p)
    rows = read_rows(p)
    assert len(rows) == 2
    assert rows[0]["label"] == "a"
    assert rows[1]["n_bf"] == "60"
    assert set(rows[0].keys()) == set(RunRecord.FIELDS)
