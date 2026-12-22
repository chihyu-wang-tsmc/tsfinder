import pytest
from gpu_dft_diagnose.report.plots import plot_scaling, plot_stack

plt = pytest.importorskip("matplotlib")   # skip if plots extra not installed

def _rows():
    return [{"functional": "pbe", "n_bf": str(n), "size": str(i + 1),
             "total_wall": str(float(n) ** 3 * 1e-4),
             "jk": str(float(n) ** 3 * 6e-5), "diag": "0.1", "xc": "0.1",
             "df": "0.0", "other": "0.1"}
            for i, n in enumerate((30, 60, 120))]

def test_plot_scaling_writes_file(tmp_path):
    path = plot_scaling(_rows(), tmp_path)
    assert path is not None and path.endswith(".png")
    assert (tmp_path / "scaling.png").exists()

def test_plot_stack_writes_file(tmp_path):
    path = plot_stack(_rows(), tmp_path)
    assert (tmp_path / "stack.png").exists()
