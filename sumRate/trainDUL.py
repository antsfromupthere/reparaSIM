import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
WEIGHTS = Path(__file__).resolve().parent / "weights"

from utils.runner import PAIRS, load_data

import argparse
import copy
import math

import numpy as np
import torch

from configs.dul import CONFIG
from core.ddpg import Critic, DDPGEnvironment, make_actor, make_config
from core.dul import MappingNetwork, width_for_budget
from utils.sim_model import make_realizations, make_system

K = 4
P_max_dBm = 15.0
qos_threshold = 1.0
seed = 42


def build(L, N, device):
    W_T, W_T_1, Corr_T_sqrt, pathloss, Pt, sigma2 = make_system(L, N, K, P_max_dBm)
    environment = DDPGEnvironment(W_T_1, W_T, pathloss, L, N, K, Pt, sigma2, qos_threshold, device)
    train_np, _ = make_realizations(Corr_T_sqrt, pathloss, K, N, L, CONFIG["train_channels"],
                                    seed=CONFIG["train_seed"])
    return environment, torch.as_tensor(train_np, device=device).cfloat()


@torch.no_grad()
def evaluate(environment, network, channels):
    network.eval()
    metrics = environment.physical_metrics(channels, network(environment.encode_csi(channels)))
    network.train()
    return float(metrics["sum_rate"].mean())


def train(L, N, device):
    configuration_seed = seed + L * 10_000 + N * 10
    environment, train_channels = build(L, N, device)
    validation_channels = torch.as_tensor(
        load_data("sumRate", L, N)["G"][:CONFIG["validation_channels"]], device=device).cfloat()

    config = make_config(L, N, K)
    actor = make_actor(environment, config)
    critic = Critic(environment.state_dim, environment.action_dim, config.critic_hidden_1, config.critic_hidden_2)
    budget = sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters())
    torch.manual_seed(configuration_seed)
    np.random.seed(configuration_seed)
    width = width_for_budget(environment.csi_dim, environment.phase_control_dim, K, budget)
    network = MappingNetwork(environment.csi_dim, environment.phase_control_dim, K, width).to(device)
    power_parameters = list(network.power_head.parameters())
    power_ids = {id(p) for p in power_parameters}
    other_parameters = [p for p in network.parameters() if id(p) not in power_ids]
    optimizer = torch.optim.Adam([
        {"params": other_parameters, "lr": CONFIG["lr"]},
        {"params": power_parameters, "lr": CONFIG["lr"] * CONFIG["power_lr_ratio"]},
    ])
    generator = torch.Generator(device=device)
    generator.manual_seed(configuration_seed + 1)

    updates = CONFIG["updates"]
    best = {"validation": -math.inf, "update": 0, "state_dict": None}
    network.train()
    for update in range(1, updates + 1):
        lr = CONFIG["min_lr"] + 0.5 * (CONFIG["lr"] - CONFIG["min_lr"]) * (1.0 + math.cos(math.pi * (update - 1) / updates))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.param_groups[1]["lr"] = lr * CONFIG["power_lr_ratio"]
        indices = torch.randint(CONFIG["train_channels"], (CONFIG["batch_size"],), device=device, generator=generator)
        batch = train_channels.index_select(0, indices)
        loss = -environment.physical_metrics(batch, network(environment.encode_csi(batch)))["sum_rate"].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if update % CONFIG["eval_interval"] == 0 or update == updates:
            validation = evaluate(environment, network, validation_channels)
            if validation > best["validation"]:
                best = {"validation": validation, "update": update, "state_dict": copy.deepcopy(network.state_dict())}
            if update % CONFIG["progress_interval"] == 0 or update == updates:
                print(f"L = {L}, N = {N}, update {update:,}/{updates:,}, validation = {validation:.3f} bps/Hz, "
                      f"selected update {best['update']:,}", flush=True)
                torch.save({"state_dict": best["state_dict"], "width": width}, WEIGHTS / f"DUL_L{L}_N{N}.pt")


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
    WEIGHTS.mkdir(exist_ok=True)
    for L, N in (PAIRS if args.L is None else ((args.L, args.N),)):
        train(L, N, device)


if __name__ == "__main__":
    main()
