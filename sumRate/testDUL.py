import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
WEIGHTS = Path(__file__).resolve().parent / "weights"

from utils.runner import PAIRS, load_data, user_rates

import argparse

import numpy as np
import torch

from core.dul import MappingNetwork
from trainDUL import K, build, evaluate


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

    for L, N in (PAIRS if args.L is None else ((args.L, args.N),)):
        environment, train_channels = build(L, N, device)
        data = load_data("sumRate", L, N)
        checkpoint = torch.load(WEIGHTS / f"DUL_L{L}_N{N}.pt", map_location=device, weights_only=True)
        network = MappingNetwork(environment.csi_dim, environment.phase_control_dim, K, checkpoint["width"]).to(device)
        network.load_state_dict(checkpoint["state_dict"])
        network.eval()

        channels = torch.as_tensor(data["G"][:args.mc], device=device).cfloat()
        with torch.no_grad():
            action = environment.canonicalize_action(network(environment.encode_csi(channels)))
        action = action.double().cpu().numpy()
        size = L * N
        phases = (action[:, :size] + 1j * action[:, size:2 * size]).reshape(-1, L, N)
        powers = float(data["Pt"]) * action[:, 2 * size:]
        sum_rates = [user_rates(data["W_T_1"], data["W_T"], data["G"][mc], phases[mc].T, powers[mc],
                                float(data["sigma2"])).sum() for mc in range(args.mc)]
        print(f"L = {L}, N = {N}, "
              f"DUL (training) = {evaluate(environment, network, train_channels):.3f} bps/Hz over "
              f"{train_channels.shape[0]} channels, "
              f"DUL = {np.mean(sum_rates):.3f} bps/Hz over {args.mc} channels", flush=True)


if __name__ == "__main__":
    main()
