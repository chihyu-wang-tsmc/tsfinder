import math
from gpu_dft_diagnose.runner.timing import parse_stage_timings

SAMPLE = """
init guess
    CPU time for vj and vk      1.20 sec, wall time  0.80 sec
    CPU time for vxc            0.40 sec, wall time  0.30 sec
    CPU time for eig            0.10 sec, wall time  0.05 sec
    CPU time for vj and vk      1.10 sec, wall time  0.70 sec
    CPU time for vxc            0.35 sec, wall time  0.25 sec
    CPU time for eig            0.10 sec, wall time  0.05 sec
scf converged
"""

def test_parse_sums_by_stage():
    st = parse_stage_timings(SAMPLE, total_wall=3.0)
    assert math.isclose(st.jk, 1.5, abs_tol=1e-9)     # 0.80 + 0.70
    assert math.isclose(st.xc, 0.55, abs_tol=1e-9)    # 0.30 + 0.25
    assert math.isclose(st.diag, 0.10, abs_tol=1e-9)  # 0.05 + 0.05
    assert math.isclose(st.other, 3.0 - 2.15, abs_tol=1e-9)

def test_df_stage_detected():
    log = "    CPU time for df cderi     0.50 sec, wall time  0.40 sec\n"
    st = parse_stage_timings(log, total_wall=1.0)
    assert math.isclose(st.df, 0.40, abs_tol=1e-9)
    assert math.isclose(st.other, 0.60, abs_tol=1e-9)

def test_other_never_negative_and_clamps():
    # known wall (2.0) exceeds total (1.0) -> proportional clamp, other == 0
    log = ("    CPU time for vj and vk  9 sec, wall time  1.0 sec\n"
           "    CPU time for vxc        9 sec, wall time  1.0 sec\n")
    st = parse_stage_timings(log, total_wall=1.0)
    assert st.other == 0.0
    assert math.isclose(st.total, 1.0, abs_tol=1e-9)
    assert math.isclose(st.jk, 0.5, abs_tol=1e-9)

def test_unknown_lines_go_to_other():
    log = "    CPU time for something_weird  1 sec, wall time  0.3 sec\n"
    st = parse_stage_timings(log, total_wall=1.0)
    assert st.jk == 0.0 and math.isclose(st.other, 1.0, abs_tol=1e-9)


GPU_LOG = """
    CPU time for vxc      9 sec, wall time  0.40 sec, GPU time 400.0 ms
    CPU time for veff     9 sec, wall time  1.00 sec, GPU time 1000.0 ms
    CPU time for SCF initialization  9 sec, wall time 1.39 sec, GPU time 1394 ms
    CPU time for vxc      9 sec, wall time  0.10 sec, GPU time 100.0 ms
    CPU time for veff     9 sec, wall time  0.50 sec, GPU time 500.0 ms
    CPU time for cycle=1  9 sec, wall time  0.60 sec, GPU time 600.0 ms
    CPU time for SCF      9 sec, wall time  3.00 sec, GPU time 3000.0 ms
"""
# Sum(vxc) = 0.50, Sum(veff) = 1.50 -> xc=0.50, jk=1.00 ; total_wall passed = 3.0 -> other = 1.50

CPU_LOG = """
    CPU time for setting up grids  9 sec, wall time 0.20 sec
    CPU time for vxc      9 sec, wall time  0.30 sec
    CPU time for cycle= 1 9 sec, wall time  0.90 sec
    CPU time for vxc      9 sec, wall time  0.20 sec
    CPU time for cycle= 2 9 sec, wall time  0.80 sec
    CPU time for SCF      9 sec, wall time  2.00 sec
"""
# Sum(vxc) = 0.50 -> xc=0.50, jk=0, df=0, diag=0 ; total_wall passed = 2.0 -> other = 1.50


def test_gpu4pyscf_veff_minus_vxc():
    st = parse_stage_timings(GPU_LOG, total_wall=3.0)
    assert math.isclose(st.xc, 0.50, abs_tol=1e-9)
    assert math.isclose(st.jk, 1.00, abs_tol=1e-9)
    assert st.diag == 0.0
    assert st.df == 0.0
    assert math.isclose(st.total, 3.0, abs_tol=1e-9)


def test_gpu_aggregate_lines_excluded():
    st = parse_stage_timings(GPU_LOG, total_wall=3.0)
    # cycle=1 (0.60) and SCF initialization (1.39) and SCF (3.00) must NOT inflate jk/xc
    assert math.isclose(st.xc, 0.50, abs_tol=1e-9)
    assert math.isclose(st.jk, 1.00, abs_tol=1e-9)
    assert math.isclose(st.total, 3.0, abs_tol=1e-9)


def test_cpu_pyscf_only_xc_separable():
    st = parse_stage_timings(CPU_LOG, total_wall=2.0)
    assert math.isclose(st.xc, 0.50, abs_tol=1e-9)
    assert st.jk == 0.0
    assert math.isclose(st.other, 1.50, abs_tol=1e-9)
    assert math.isclose(st.total, 2.0, abs_tol=1e-9)
