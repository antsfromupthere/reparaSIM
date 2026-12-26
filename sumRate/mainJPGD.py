import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.runner import run_sweep

from configs.jpgd import CONFIG
from core.jpgd import jpgd_sum_rate


def make_solver(L, N, data, args):
    def solve(mc):
        return jpgd_sum_rate(data["W_T_1"], data["W_T"], data["G"][mc], float(data["Pt"]), float(data["sigma2"]),
                             data["phase_init"][mc], device=args.device, **CONFIG[(L, N)])
    return solve


if __name__ == "__main__":
    run_sweep("JPGD", "sumRate", make_solver, "sum")
