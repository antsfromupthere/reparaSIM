import math
import time

import numpy as np
import torch

SCALE = 1.0e5
TWO_PI = 2 * math.pi


def project_budget(ratio):
    clipped = [max(x, 0.0) for x in ratio]
    if sum(clipped) <= 1.0:
        return clipped
    ordered, cumulative, tau = sorted(ratio, reverse=True), 0.0, 0.0
    for k, x in enumerate(ordered, 1):
        cumulative += x
        if x - (cumulative - 1.0) / k > 0:
            tau = (cumulative - 1.0) / k
    return [max(x - tau, 0.0) for x in ratio]


def user_rates(theta, ratio, W1, W, H, Pt, noise):
    phase = torch.exp(1j * theta).unsqueeze(-1)
    cascade = phase[0] * W1
    for layer in range(1, theta.shape[0]):
        cascade = phase[layer] * (W @ cascade)
    gains = (H @ cascade).abs() ** 2
    power = ratio * Pt
    signal = torch.diagonal(gains) * power
    return torch.log2(1 + signal / ((gains * power).sum(1) - signal + noise))


def init_variables(phase_init, K, device):
    theta = torch.from_numpy(np.mod(np.angle(phase_init), TWO_PI).T.copy()).float().to(device).requires_grad_(True)
    ratio = torch.full((K,), 1.0 / K, device=device, requires_grad=True)
    return theta, ratio


def projected_step(theta, ratio, g_theta, g_ratio, phase_step, power_step):
    theta.add_(g_theta, alpha=phase_step / (float(g_theta.norm()) + 1e-30)).clamp_(0.0, TWO_PI)
    moved = ratio + (power_step / (float(g_ratio.norm()) + 1e-30)) * g_ratio
    ratio.copy_(torch.tensor(project_budget(moved.tolist()), device=ratio.device))


def jpgd_sum_rate(W_T_1, W_T, G, Pt, sigma2, phase_init, updates, phase_lr, power_lr, final_ratio, device="cpu"):

    t0 = time.perf_counter()
    trace = []
    device = torch.device(device)
    K = G.shape[0]
    noise = sigma2 * SCALE ** 2
    W1, W, H = (torch.from_numpy(np.asarray(a)).to(device, torch.complex64) for a in (W_T_1, W_T, G * SCALE))
    theta, ratio = init_variables(phase_init, K, device)
    best, best_theta, best_ratio = -math.inf, None, None
    for k in range(updates + 1):
        objective = user_rates(theta, ratio, W1, W, H, Pt, noise).sum()
        value = float(objective)
        if value > best:
            best, best_theta, best_ratio = value, theta.detach().clone(), ratio.detach().clone()
        trace.append((time.perf_counter() - t0, best))
        if k == updates:
            break
        g_theta, g_ratio = torch.autograd.grad(objective, (theta, ratio))
        cosine = 0.5 * (1 + math.cos(math.pi * k / (updates - 1)))
        decay = final_ratio + (1 - final_ratio) * cosine
        with torch.no_grad():
            projected_step(theta, ratio, g_theta, g_ratio, decay * phase_lr, decay * power_lr)

    phase = np.exp(1j * best_theta.double().cpu().numpy()).T
    power = best_ratio.double().cpu().numpy() * Pt
    return phase, power, trace


def jpgd_min_rate(W_T_1, W_T, G, Pt, sigma2, phase_init, time_limit, phase_lr, power_lr):

    K = G.shape[0]
    noise = sigma2 * SCALE ** 2
    W1, W, H = (torch.from_numpy(np.asarray(a)).to(torch.complex64) for a in (W_T_1, W_T, G * SCALE))
    theta, ratio = init_variables(phase_init, K, "cpu")
    best, best_theta, best_ratio = -math.inf, None, None
    trace = []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 <= time_limit:
        objective = user_rates(theta, ratio, W1, W, H, Pt, noise).min()
        minimum = float(objective)
        if minimum > best:
            best, best_theta, best_ratio = minimum, theta.detach().clone(), ratio.detach().clone()
        trace.append((time.perf_counter() - t0, minimum))
        g_theta, g_ratio = torch.autograd.grad(objective, (theta, ratio))
        with torch.no_grad():
            projected_step(theta, ratio, g_theta, g_ratio, phase_lr, power_lr)

    phase = np.exp(1j * best_theta.double().numpy()).T
    power = best_ratio.double().numpy() * Pt
    return phase, power, trace
