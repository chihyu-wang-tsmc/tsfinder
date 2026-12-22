from gpu_dft_diagnose.report.markdown import build_report


def _row(fn, n_bf, total, jk, label=None, basis="def2-svp", df_on="False"):
    if label is None:
        label = f"alkane_n{n_bf}"
    return {"functional": fn, "basis": basis, "label": label,
            "size": str(n_bf // 10), "n_bf": str(n_bf), "n_atom": "8",
            "total_wall": str(total), "jk": str(jk), "diag": str(total * 0.1),
            "xc": str(total * 0.1), "df": "0.0",
            "other": str(total - jk - total * 0.2), "scf_iters": "8",
            "engine": "gpu", "df_on": df_on}


def test_report_has_headline_and_tables():
    rows = [_row("b3lyp", 30, 1.0, 0.7), _row("b3lyp", 60, 8.0, 5.6),
            _row("b3lyp", 120, 64.0, 44.8)]
    md = build_report(rows, {"b_exponent": 2.7})
    assert "# " in md                       # has a title
    assert "Diagnosis" in md
    assert "Amdahl" in md
    assert "b3lyp" in md
    assert "exponent" in md.lower()


def test_report_deterministic():
    rows = [_row("pbe", 30, 1.0, 0.3), _row("pbe", 60, 8.0, 2.4),
            _row("pbe", 120, 64.0, 19.2)]
    assert build_report(rows, {"b_exponent": 2.7}) == build_report(rows, {"b_exponent": 2.7})


def test_report_flags_disease_B_for_cubic():
    rows = [_row("pbe", 30, 1.0, 0.3), _row("pbe", 60, 8.0, 2.4),
            _row("pbe", 120, 64.0, 19.2)]     # exact N^3
    md = build_report(rows, {"b_exponent": 2.7})
    assert "Disease B" in md


def test_report_empty_rows():
    md = build_report([], {"b_exponent": 2.7})
    assert "# " in md
    assert "No runs to report." in md


def test_report_single_row_functional():
    rows = [_row("b3lyp", 30, 1.0, 0.7)]
    md = build_report(rows, {"b_exponent": 2.7})
    assert "insufficient data" in md.lower()


def test_separate_ladders_not_blended():
    rows = [
        _row("pbe", 30, 1.0, 0.7, label="alkane_n1"),
        _row("pbe", 60, 8.0, 5.6, label="alkane_n2"),
        _row("pbe", 120, 64.0, 44.8, label="alkane_n3"),
        _row("pbe", 40, 2.0, 1.4, label="water_m1"),
        _row("pbe", 80, 16.0, 11.2, label="water_m2"),
        _row("pbe", 160, 128.0, 89.6, label="water_m3"),
    ]
    md = build_report(rows, {"b_exponent": 2.7})
    assert "## Scaling — pbe / alkane / def2-svp / df=False" in md
    assert "## Scaling — pbe / water / def2-svp / df=False" in md


def test_df_variants_not_collapsed():
    rows = [
        _row("b3lyp", 30, 1.0, 0.7, label="alkane_n1", df_on="False"),
        _row("b3lyp", 60, 8.0, 5.6, label="alkane_n2", df_on="False"),
        _row("b3lyp", 120, 64.0, 44.8, label="alkane_n3", df_on="False"),
        _row("b3lyp", 30, 0.9, 0.6, label="alkane_n1", df_on="True"),
        _row("b3lyp", 60, 7.0, 4.9, label="alkane_n2", df_on="True"),
        _row("b3lyp", 120, 56.0, 39.2, label="alkane_n3", df_on="True"),
    ]
    md = build_report(rows, {"b_exponent": 2.7})
    assert "df=False" in md
    assert "df=True" in md


def test_report_has_joint_ceiling():
    rows = [_row("b3lyp", 30, 1.0, 0.7), _row("b3lyp", 60, 8.0, 5.6),
            _row("b3lyp", 120, 64.0, 44.8)]
    md = build_report(rows, {"b_exponent": 2.7})
    assert "Joint ceiling" in md
    assert "top-2" in md


def test_headline_picks_multi_point_group():
    rows = [
        _row("pbe", 30, 1.0, 0.7, label="alkane_n1", basis="def2-svp"),
        _row("pbe", 60, 8.0, 5.6, label="alkane_n2", basis="def2-svp"),
        _row("pbe", 120, 64.0, 44.8, label="alkane_n3", basis="def2-svp"),
        # largest single N_bf, but a singleton def2-tzvp spot-check group.
        _row("pbe", 200, 500.0, 350.0, label="alkane_n4", basis="def2-tzvp"),
    ]
    md = build_report(rows, {"b_exponent": 2.7})
    diag_section = md.split("## Diagnosis")[1].split("## Scaling")[0]
    assert "insufficient data" not in diag_section.lower()
    assert "exponent" in diag_section.lower()
