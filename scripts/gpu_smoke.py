"""Manual GPU validation: run one alkane on the GPU and print the record."""
from gpu_dft_diagnose.systems.ladders import alkane
from gpu_dft_diagnose.runner.backends import get_backend
from gpu_dft_diagnose.runner.driver import run_single_point

if __name__ == "__main__":
    rec = run_single_point(alkane(3), "b3lyp", "def2-svp", True, get_backend("gpu"), "smoke")
    print(rec.to_row())
    print("stage timings:", rec.timings.as_dict())
