import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.runner import LAYER_PAIRS, run_sweep

import numpy as np

from configs.vdBsum import CONFIG
from core.vdBsum import solve_vd_bsum


def make_solver(L, N, data, args):
    def solve(mc):
        G = data["G"][mc]
        K = G.shape[0]
        Pt = float(data["Pt"])
        p_init = np.full(K, Pt / K, dtype=np.float64)
        _, phase, p, _, _, trace = solve_vd_bsum(data["W_T_1"], data["W_T"], G, Pt, float(data["sigma2"]),
                                                 data["phase_init"][mc].copy(), p_init, **CONFIG[(L, N)])
        return phase, np.maximum(p, 0.0), trace
    return solve


if __name__ == "__main__":
    run_sweep("VD-BSUM", "sumRate", make_solver, "sum", pairs=LAYER_PAIRS, qos=1.0)
