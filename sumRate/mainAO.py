import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.runner import LAYER_PAIRS, run_sweep

import numpy as np

from configs.ao import CONFIG
from core.algoAO import algo_aoga


def make_solver(L, N, data, args):
    def solve(mc):
        G = data["G"][mc]
        K = G.shape[0]
        Pt = float(data["Pt"])
        p_init = np.full(K, Pt / K, dtype=np.float64)
        _, phase, p, _, trace = algo_aoga(data["phase_init"][mc].copy(), Pt, p_init, data["W_T_1"], data["W_T"],
                                          L, N, K, G, float(data["sigma2"]), **CONFIG[(L, N)])
        return phase, p, trace
    return solve


if __name__ == "__main__":
    run_sweep("AO", "sumRate", make_solver, "sum", pairs=LAYER_PAIRS)
