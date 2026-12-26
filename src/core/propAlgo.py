import math
import time

import numpy as np
import torch

SCALE = 1.0e5


def init_weights(phase_init, K, device):
    theta = torch.from_numpy(np.angle(phase_init).T.copy()).float().to(device)
    weights = torch.stack([theta.cos(), theta.sin()], -1).requires_grad_(True)
    power_logits = torch.zeros(K, device=device, requires_grad=True)
    return theta, weights, power_logits


def received_power(phase, power_logits, W1, W, H, Pt):
    cascade = phase[0] * W1
    for layer in range(1, phase.shape[0]):
        cascade = phase[layer] * (W @ cascade)
    gains = (H @ cascade).abs() ** 2
    power = torch.softmax(power_logits, 0) * Pt
    signal = torch.diagonal(gains) * power
    return signal, (gains * power).sum(1) - signal


def phy_awa_pri_dual(W_T_1, W_T, G, Pt, sigma2, phase_init, updates, phase_lr, power_lr, momentum,
                     momentum_final=None, power_momentum=None, final_ratio=1.0, anneal=0.0, anneal_len=1.0,
                     log_weight=0.0, log_len=0.0, ema_decay=None, ema_milestones=(), qos_threshold=None,
                     dual_lr=0.0, lambda_max=100.0, lambda_min=1.0e-6, device="cpu"):

    t0 = time.perf_counter()
    trace = []
    device = torch.device(device)
    K = G.shape[0]
    noise = sigma2 * SCALE ** 2
    W1, W, H = (torch.from_numpy(np.asarray(a)).to(device, torch.complex64) for a in (W_T_1, W_T, G * SCALE))
    theta, weights, power_logits = init_weights(phase_init, K, device)
    params = (weights, power_logits)
    velocity = [torch.zeros_like(p) for p in params]
    power_mu = momentum if power_momentum is None else power_momentum
    steps = (phase_lr / (1.0 - momentum), power_lr / (1.0 - power_mu))
    lambdas = torch.zeros(K, device=device)
    milestones = set(int(m) for m in ema_milestones)
    ema = torch.polar(torch.ones_like(theta), theta) if ema_decay is not None else None
    best = {"score": -math.inf, "rate": 0.0, "theta": None, "logits": None}

    def record(signal, interference, phase_angle):
        rates = torch.log2(1 + signal / (interference + noise))
        value = float(rates.sum())
        feasible = qos_threshold is None or float(rates.min()) >= qos_threshold
        score = value if feasible else value - 1.0e3
        if score > best["score"]:
            best.update(score=score, rate=value, theta=phase_angle.detach().clone(),
                        logits=power_logits.detach().clone())
        return rates

    for k in range(updates + 1):
        theta = torch.atan2(weights[..., 1], weights[..., 0])
        signal, interference = received_power(torch.exp(1j * theta).unsqueeze(-1), power_logits, W1, W, H, Pt)
        with torch.no_grad():
            rates = record(signal, interference, theta)
            if ema is not None and k in milestones:
                averaged = torch.angle(ema)
                record(*received_power(torch.exp(1j * averaged).unsqueeze(-1), power_logits, W1, W, H, Pt), averaged)
        trace.append((time.perf_counter() - t0, best["rate"]))
        if k == updates:
            break

        progress = k / (updates - 1)
        boost = 10 ** (anneal * max(1 - progress / anneal_len, 0))
        annealed_rates = torch.log2(1 + signal / (interference + noise * boost))
        loss = -annealed_rates.sum()
        if log_weight and progress < log_len:
            loss = loss - log_weight * torch.log(annealed_rates + 1e-3).sum()
        if qos_threshold is not None:
            violation = qos_threshold - torch.log2(1 + signal / (interference + noise))
            loss = loss + (lambdas * violation).sum()
        gradients = torch.autograd.grad(loss, params)

        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        decay = final_ratio + (1 - final_ratio) * cosine
        mu = momentum if momentum_final is None else momentum + (momentum_final - momentum) * progress
        with torch.no_grad():
            for p, g, v, step, m in zip(params, gradients, velocity, steps, (mu, power_mu)):
                v.mul_(m).add_(g, alpha=(1 - m) / (float(g.norm()) + 1e-30))
                p.sub_(v, alpha=step * decay)
            if qos_threshold is not None:
                violation = qos_threshold - rates
                lambdas.add_(violation, alpha=dual_lr / (float(violation.norm()) + 1.0e-6))
                lambdas.clamp_(min=lambda_min, max=lambda_max)
            if ema is not None:
                unit = weights / weights.norm(dim=-1, keepdim=True)
                ema.mul_(ema_decay).add_(torch.view_as_complex(unit), alpha=1.0 - ema_decay)

    phase = np.exp(1j * best["theta"].double().cpu().numpy()).T
    power = torch.softmax(best["logits"].double(), 0).cpu().numpy() * Pt
    return phase, power, trace


def phy_awa_min_rate(W_T_1, W_T, G, Pt, sigma2, phase_init, time_limit, updates, phase_lr, power_lr, momentum,
                     anneal, anneal_len, anneal_shape, sharpness_start, sharpness_final):

    K = G.shape[0]
    noise = sigma2 * SCALE ** 2
    W1, W, H = (torch.from_numpy(np.asarray(a)).to(torch.complex64) for a in (W_T_1, W_T, G * SCALE))
    theta, weights, power_logits = init_weights(phase_init, K, "cpu")
    params = (weights, power_logits)
    velocity = [torch.zeros_like(p) for p in params]
    steps = (phase_lr / (1 - momentum), power_lr / (1 - momentum))
    best, best_theta, best_logits = -math.inf, None, None
    trace = []
    k = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 <= time_limit:
        progress = min(k, updates - 1) / updates
        theta = torch.atan2(weights[..., 1], weights[..., 0])
        signal, interference = received_power(torch.exp(1j * theta).unsqueeze(-1), power_logits, W1, W, H, Pt)
        with torch.no_grad():
            minimum = float(torch.log2(1 + signal / (interference + noise)).min())
            if minimum > best:
                best, best_theta, best_logits = minimum, theta.detach().clone(), power_logits.detach().clone()
        trace.append((time.perf_counter() - t0, minimum))

        boost = 10 ** (anneal * max(1 - progress / anneal_len, 0) ** anneal_shape)
        rates = torch.log2(1 + signal / (interference + noise * boost))
        beta = sharpness_start * (sharpness_final / sharpness_start) ** progress
        loss = torch.logsumexp(-beta * rates, 0) / beta
        gradients = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for p, g, v, step in zip(params, gradients, velocity, steps):
                v.mul_(momentum).add_(g, alpha=(1 - momentum) / (float(g.norm()) + 1e-30))
                p.sub_(v, alpha=step)
        k += 1

    phase = np.exp(1j * best_theta.double().numpy()).T
    power = torch.softmax(best_logits.double(), 0).numpy() * Pt
    return phase, power, trace
