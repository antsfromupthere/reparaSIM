import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import gc
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAIRS = ((3, 49), (6, 49), (9, 49), (6, 64))
LAYER_PAIRS = tuple((L, N) for N in (49, 100) for L in range(1, 10))


def load_data(case, L, N):
    with np.load(ROOT / case / "data" / f"L{L}_N{N}.npz") as data:
        return {key: data[key] for key in data.files}


def user_rates(W_T_1, W_T, G, phase, power, sigma2):
    cascade = phase[:, 0, None] * W_T_1
    for layer in range(1, phase.shape[1]):
        cascade = phase[:, layer, None] * (W_T @ cascade)
    gains = np.abs(G @ cascade) ** 2
    signal = np.diag(gains) * power
    return np.log2(1.0 + signal / (gains @ power - signal + sigma2))


def parse_args(pairs=PAIRS):
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=None)
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--mc", type=int, default=300)
    parser.add_argument("--cpu", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.pairs = pairs if args.L is None else ((args.L, args.N),)
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    return args


def run_sweep(method, case, make_solver, metric, pairs=PAIRS, qos=None):
    args = parse_args(pairs)
    import torch
    torch.set_num_threads(1)
    folder = Path("results")
    folder.mkdir(exist_ok=True)
    for L, N in args.pairs:
        data = load_data(case, L, N)
        solve = make_solver(L, N, data, args)
        solve(0)
        values, runtimes, feasibles = [], [], []
        with (folder / f"{method}_L{L}_N{N}.jsonl").open("w", encoding="utf-8") as stream:
            for mc in range(args.mc):
                gc.collect()
                phase, power, trace = solve(mc)
                rates = user_rates(data["W_T_1"], data["W_T"], data["G"][mc], phase, power, float(data["sigma2"]))
                value = float(rates.sum() if metric == "sum" else rates.min())
                values.append(value)
                feasibles.append(qos is None or bool(rates.min() >= qos - 1.0e-6))
                runtimes.append(trace[-1][0])
                stream.write(json.dumps({
                    "realization": mc, "rate": value, "rates": rates.tolist(), "runtime": trace[-1][0],
                    "t": [round(row[0], 7) for row in trace], "r": [round(float(row[1]), 5) for row in trace],
                }) + "\n")
                stream.flush()
        name = "Avg. Sum-Rate" if metric == "sum" else "Avg. Min-Rate"
        if qos is None:
            average = f"{np.mean(values):.3f} bps/Hz"
        else:
            kept = [value for value, feasible in zip(values, feasibles) if feasible]
            average = (f"{np.mean(kept):.3f} bps/Hz" if kept else "none") + f" over {len(kept)} feasible of {len(values)}"
        print(f"{method}: L = {L}, N = {N}, {name} = {average}, "
              f"Avg. Runtime = {np.mean(runtimes):.3f} sec", flush=True)
