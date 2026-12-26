import math
import time

import numpy as np

LN2 = math.log(2.0)


def effective_channel(G, W_T_1, W_T, phase):
    cascade = phase[:, 0, None] * W_T_1
    for layer in range(1, phase.shape[1]):
        cascade = phase[:, layer, None] * (W_T @ cascade)
    return G @ cascade


def bisect(excess, relative_width, floor):
    multiplier = 3000.0
    while excess(multiplier) > 0.0 and multiplier < 1.0e300:
        multiplier *= 100.0
    upper, lower = multiplier, 1.0e-7
    while True:
        multiplier = 0.5 * (upper + lower)
        if excess(multiplier) >= 0.0:
            lower = multiplier
        else:
            upper = multiplier
        if (upper - lower) / upper <= relative_width or multiplier < floor:
            return multiplier


def update_z_eta(target, eta_target, b12, b22, c):
    K = target.shape[0]
    z = target.copy()
    eta = eta_target.copy()
    diagonal = np.arange(K)
    target_kk = target[diagonal, diagonal]
    r_all = np.real(b12 * target_kk)
    q_all = np.abs(b12) ** 2
    energy_all = np.sum(np.abs(target) ** 2, axis=1)
    violation = 2.0 * r_all + b22 * energy_all + LN2 * eta_target - c
    for k in np.flatnonzero(violation > 0.0):
        r, q, energy = float(r_all[k]), float(q_all[k]), float(energy_all[k])
        b, e, ck = float(b22[k]), float(eta_target[k]), float(c[k])

        def excess(lam):
            d = 1.0 + lam * b
            return (
                2.0 * (r - lam * q) / d
                + b * (energy - 2.0 * lam * r + lam * lam * q) / (d * d)
                + LN2 * (e - 0.5 * LN2 * lam)
                - ck
            )

        lam = bisect(excess, 1.0e-3, 1.0e-4)
        d = 1.0 + lam * b
        z[k] = target[k] / d
        z[k, k] = (target_kk[k] - lam * np.conj(b12[k])) / d
        eta[k] = e - 0.5 * LN2 * lam
    return z, eta


def update_amplitude(effective, consensus, Pt):
    K = effective.shape[0]
    numerator = np.sum(np.real(np.conj(effective) * consensus), axis=0).tolist()
    denominator = np.sum(np.abs(effective) ** 2, axis=0).tolist()

    def amplitude(beta):
        return [max(0.0, n / (d + K * beta)) for n, d in zip(numerator, denominator)]

    result = amplitude(0.0)
    if sum(a * a for a in result) > Pt:
        beta = bisect(lambda b: sum(a * a for a in amplitude(b)) - Pt, 1.0e-4, 1.0e-5)
        result = amplitude(beta)
    return np.asarray(result, dtype=float)


def update_phase(G, W_T_1, W_T, phase, amplitude, consensus):
    K, N = G.shape
    L = phase.shape[1]
    backward = [None] * L
    backward[L - 1] = G
    for layer in range(L - 2, -1, -1):
        backward[layer] = (backward[layer + 1] * phase[None, :, layer + 1]) @ W_T
    forward = W_T_1 * amplitude[None, :]
    target = np.conj(consensus).reshape(-1)
    for layer in range(L):
        if layer > 0:
            forward = W_T @ (phase[:, layer - 1, None] * forward)
        t2 = (backward[layer][:, None, :] * forward.T[None, :, :]).reshape(K * K, N)
        linear = target @ t2
        quadratic = t2.conj().T @ t2
        diagonal = np.real(np.diag(quadratic)).copy()
        theta = phase[:, layer].copy()
        for n in range(N):
            t = linear[n] - np.vdot(theta, quadratic[:, n]) + np.conj(theta[n]) * diagonal[n]
            magnitude = abs(t)
            if magnitude > 0.0:
                theta[n] = np.conj(t) / magnitude
        phase[:, layer] = theta
    return phase


def consensus_admm(W_T_1, W_T, G, Pt, sigma2, phase_init, power_init, penalty=100.0,
                   max_outer=8000, max_inner=5000, outer_tolerance=1.0e-5, inner_tolerance=1.0e-4,
                   enlarge=5.0):

    t0 = time.perf_counter()
    trace = []
    W_T_1 = np.asarray(W_T_1, dtype=np.complex128)
    W_T = np.asarray(W_T, dtype=np.complex128)
    H = np.asarray(G, dtype=np.complex128) * 10.0 ** enlarge
    noise = float(sigma2) * 10.0 ** (2.0 * enlarge)
    K = H.shape[0]
    diagonal = np.arange(K)

    phase = np.array(phase_init, dtype=np.complex128)
    phase /= np.abs(phase)
    amplitude = np.sqrt(np.asarray(power_init, dtype=float))
    z_dual = np.zeros((K, K), dtype=np.complex128)
    eta_dual = np.zeros(K)
    previous_minimum = 0.0
    effective = effective_channel(H, W_T_1, W_T, phase)

    def current_rates():
        power = amplitude ** 2
        if power.sum() > Pt:
            power = power * (Pt / power.sum())
        gains = np.abs(effective) ** 2
        signal = np.diag(gains) * power
        return np.log2(1.0 + signal / (gains @ power - signal + noise)), power

    for outer in range(max_outer + 1):
        z0 = effective * amplitude[None, :]
        z0_kk = z0[diagonal, diagonal]
        signal = np.abs(z0_kk) ** 2
        total = np.sum(np.abs(z0) ** 2, axis=1) + noise
        interference = total - signal
        sinr = signal / interference
        minimum = float(np.min(np.log2(1.0 + sinr)))
        if outer > 0 and minimum > previous_minimum > 0.0 \
                and (minimum - previous_minimum) / previous_minimum < outer_tolerance:
            break
        if outer >= max_outer:
            break
        previous_minimum = minimum
        b12 = -np.conj(z0_kk) / interference
        b22 = signal / (interference * total)
        c = np.log1p(sinr) - sinr - b22 * noise
        gamma = minimum
        previous_eta = 0.0
        for _ in range(max_inner):
            current = effective * amplitude[None, :]
            z, eta = update_z_eta(current - z_dual, gamma - eta_dual, b12, b22, c)
            consensus = z + z_dual
            amplitude = update_amplitude(effective, consensus, Pt)
            phase = update_phase(H, W_T_1, W_T, phase, amplitude, consensus)
            effective = effective_channel(H, W_T_1, W_T, phase)
            gamma = (float(np.sum(eta + eta_dual)) + 1.0 / penalty) / K
            eta_dual = eta_dual + eta - gamma
            z_dual = consensus - effective * amplitude[None, :]
            trace.append((time.perf_counter() - t0, float(np.min(current_rates()[0]))))
            eta_minimum = float(np.min(eta))
            if eta_minimum > previous_eta and (eta_minimum - previous_eta) / eta_minimum < inner_tolerance:
                break
            previous_eta = eta_minimum

    _, power = current_rates()
    return phase, power, trace
