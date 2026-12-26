import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.runner import run_sweep

from configs.sacDDPG import CONFIG
from core.sacDDPG import SIMMaxMinProblem, make_config, sac_ddpg


def make_solver(L, N, data, args):
    cfg = dict(CONFIG[(L, N)])
    time_limit, steps, seed_offset = cfg.pop("time_limit"), cfg.pop("steps"), cfg.pop("seed_offset")
    config = make_config(**cfg)

    def problem(mc):
        return SIMMaxMinProblem(data["W_T_1"], data["W_T"], data["G"][mc], float(data["Pt"]), float(data["sigma2"]),
                                data["phase_init"][mc])

    sac_ddpg(problem(0), config, 0, 1e9, steps, max_steps=300)

    def solve(mc):
        return sac_ddpg(problem(mc), config, seed_offset + mc, time_limit, steps)
    return solve


if __name__ == "__main__":
    run_sweep("SAC-DDPG", "maxMin", make_solver, "min")
