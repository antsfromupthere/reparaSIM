import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
WEIGHTS = Path(__file__).resolve().parent / "weights"

from utils.runner import PAIRS, load_data

import argparse

import numpy as np
import torch

from configs.ddpg import CONFIG
from core.ddpg import DDPGEnvironment, evaluate_actor, make_actor, make_config
from utils.sim_model import make_system

K = 4
P_max_dBm = 15.0
qos_threshold = 1.0
seed = 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=None)
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--mc", type=int, default=300)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float32)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    pairs = PAIRS if args.L is None else ((args.L, args.N),)

    for L, N in pairs:
        configuration_seed = seed + L * 10_000 + N * 10
        W_T, W_T_1, _, pathloss, Pt, sigma2 = make_system(L, N, K, P_max_dBm)
        data = load_data("sumRate", L, N)
        channels = torch.as_tensor(data["G"][:args.mc], device=device).cfloat()

        environment = DDPGEnvironment(W_T_1, W_T, pathloss, L, N, K, Pt, sigma2, qos_threshold, device)
        checkpoint = torch.load(WEIGHTS / f"DDPG_L{L}_N{N}.pt", map_location=device, weights_only=True)
        actor = make_actor(environment, make_config(L, N, K))
        actor.load_state_dict(checkpoint["actor_state_dict"])

        training_actions = checkpoint["training_best_actions"].to(device)
        training_channels = torch.as_tensor(data["G"][:training_actions.shape[0]], device=device).cfloat()
        with torch.no_grad():
            metrics = environment.physical_metrics(training_channels, training_actions)
        training_rate = float(np.mean(metrics["sum_rate"].cpu().numpy()))

        sum_rates, _, _ = evaluate_actor(
            environment, actor, channels, CONFIG["rollout_steps"], CONFIG["restarts"],
            configuration_seed + 9_000_000,
        )
        print(f"L = {L}, N = {N}, "
              f"DDPG (training) = {training_rate:.3f} bps/Hz over {training_actions.shape[0]} channels, "
              f"DDPG = {float(np.mean(sum_rates)):.3f} bps/Hz over {args.mc} channels", flush=True)


if __name__ == "__main__":
    main()
