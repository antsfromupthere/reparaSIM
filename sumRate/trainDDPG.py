import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
WEIGHTS = Path(__file__).resolve().parent / "weights"

from utils.runner import PAIRS, load_data

import argparse

import torch

from configs.ddpg import CONFIG
from core.ddpg import DDPGEnvironment, DDPGTrainer, make_config
from utils.sim_model import make_system

K = 4
P_max_dBm = 15.0
qos_threshold = 1.0
seed = 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=None)
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float32)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    pairs = PAIRS if args.L is None else ((args.L, args.N),)
    WEIGHTS.mkdir(exist_ok=True)

    for L, N in pairs:
        configuration_seed = seed + L * 10_000 + N * 10
        W_T, W_T_1, _, pathloss, Pt, sigma2 = make_system(L, N, K, P_max_dBm)
        data = load_data("sumRate", L, N)
        channels = torch.as_tensor(data["G"][:CONFIG["train_channels"]], device=device).cfloat()

        environment = DDPGEnvironment(W_T_1, W_T, pathloss, L, N, K, Pt, sigma2, qos_threshold, device)
        trainer = DDPGTrainer(environment, make_config(L, N, K), seed)

        training_best_sum = None
        training_best_action = None
        for episode in range(1, CONFIG["episodes"] + 1):
            episode_best_sum, episode_best_action = trainer.train_episode(
                channels,
                CONFIG["steps_per_episode"],
                configuration_seed + episode * 100_003,
                CONFIG["progress_interval"],
            )
            if training_best_sum is None:
                training_best_sum = episode_best_sum.clone()
                training_best_action = episode_best_action.clone()
            else:
                better = episode_best_sum > training_best_sum
                training_best_sum = torch.where(better, episode_best_sum, training_best_sum)
                training_best_action = torch.where(better.unsqueeze(1), episode_best_action,
                                                   training_best_action)
            print(f"L = {L}, N = {N}, episode {episode}/{CONFIG['episodes']}, "
                  f"DDPG (training) = {float(training_best_sum.mean().cpu()):.3f} bps/Hz", flush=True)
            torch.save(
                {
                    "actor_state_dict": trainer.actor.state_dict(),
                    "training_best_actions": training_best_action.cpu(),
                },
                WEIGHTS / f"DDPG_L{L}_N{N}.pt",
            )


if __name__ == "__main__":
    main()
