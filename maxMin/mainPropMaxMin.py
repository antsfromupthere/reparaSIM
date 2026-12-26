import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.runner import run_sweep

from configs.propMaxMin import CONFIG
from core.propAlgo import phy_awa_min_rate


def make_solver(L, N, data, args):
    def solve(mc):
        return phy_awa_min_rate(data["W_T_1"], data["W_T"], data["G"][mc], float(data["Pt"]), float(data["sigma2"]),
                                data["phase_init"][mc], **CONFIG[(L, N)])
    return solve


if __name__ == "__main__":
    run_sweep("PropMaxMin", "maxMin", make_solver, "min")
