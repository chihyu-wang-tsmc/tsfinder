# tests/test_records.py
from gpu_dft_diagnose.runner.records import StageTimings, RunRecord

def test_stage_total_and_dict():
    st = StageTimings(jk=1.0, diag=0.5, xc=0.25, df=0.1, other=0.15)
    assert st.total == 2.0
    assert st.as_dict()["xc"] == 0.25

def make_record():
    return RunRecord(
        label="alkane_n1", formula="C2H6", size=1, n_atom=8, n_bf=30,
        functional="pbe", basis="def2-svp", df_on=False, total_wall=2.0,
        timings=StageTimings(1.0, 0.5, 0.25, 0.1, 0.15), scf_iters=8,
        energy=-79.5, peak_mem_mb=100.0, engine="cpu", engine_version="pyscf-2.6",
        pyscf_version="2.6", gpu_model="none", timestamp="2026-07-06T00:00:00",
    )

def test_fields_and_to_row():
    rec = make_record()
    row = rec.to_row()
    for col in ("label", "n_bf", "jk", "diag", "xc", "df", "other", "energy"):
        assert col in row
    assert row["jk"] == "1.0"
    assert set(row.keys()) == set(RunRecord.FIELDS)
