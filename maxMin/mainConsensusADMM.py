import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils.runner import run_sweep

import numpy as np

from configs.consensusADMM import CONFIG
from core.consensusADMM import consensus_admm


def make_solver(L, N, data, args):
    def solve(mc):
        G = data["G"][mc]
        K = G.shape[0]
        Pt = float(data["Pt"])
        return consensus_admm(data["W_T_1"], data["W_T"], G, Pt, float(data["sigma2"]), data["phase_init"][mc].copy(),
                              np.full(K, Pt / K), **CONFIG[(L, N)])
    return solve


if __name__ == "__main__":
    run_sweep("ConsensusADMM", "maxMin", make_solver, "min")
