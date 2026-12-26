import time

import numpy as np
import torch

from maxmin_rl import AgentConfig, FairnessProblem, unit_modulus
from maxmin_rl.agent import HybridSACDDPGAgent
from maxmin_rl.env import FairnessEnv


def make_config(gamma, tau, actor_lr, critic_lr, batch_size, buffer_size, actor_hidden,
                critic_hidden, alpha, device):
    return AgentConfig(gamma=gamma, tau=tau, actor_lr=actor_lr, critic_lr=critic_lr,
                       batch_size=batch_size, buffer_size=buffer_size, actor_hidden=tuple(actor_hidden),
                       critic_hidden=tuple(critic_hidden), alpha=alpha, alpha_switch_step=None,
                       device=device)


class SIMMaxMinProblem(FairnessProblem):
    def __init__(self, W_T_1, W_T, G, Pt, sigma2, phase_init):
        self.W_T_1 = np.asarray(W_T_1, dtype=np.complex128)
        self.W_T = np.asarray(W_T, dtype=np.complex128)
        self.G = np.asarray(G, dtype=np.complex128)
        self.Pt, self.sigma2 = float(Pt), float(sigma2)
        self.phase_init = np.asarray(phase_init, dtype=np.complex128)
        self.N, self.L = self.phase_init.shape
        self.n_objectives = self.n_p = self.G.shape[0]
        self.n_x = 2 * self.N * self.L

    def phase(self, x):
        value = (x[0::2] + 1j * x[1::2]).reshape(self.N, self.L)
        return value / np.abs(value)

    def power(self, p):
        return np.asarray(p, dtype=np.float64) / np.sum(p) * self.Pt

    def rates(self, x, p):
        phase, power = self.phase(x), self.power(p)
        cascade = phase[:, 0, None] * self.W_T_1
        for layer in range(1, self.L):
            cascade = phase[:, layer, None] * (self.W_T @ cascade)
        gains = np.abs(self.G @ cascade) ** 2
        signal = np.diag(gains) * power
        return np.log2(1.0 + signal / (gains @ power - signal + self.sigma2))

    def initial_point(self, rng):
        flat = self.phase_init.reshape(-1)
        x = np.empty(self.n_x)
        x[0::2], x[1::2] = flat.real, flat.imag
        return x, np.full(self.n_p, 1.0 / self.n_p)

    def objectives(self, x, p):
        return np.maximum(self.rates(x, p), 1.0e-9)

    def project_x(self, x):
        return unit_modulus(x)


def sac_ddpg(problem, config, seed, time_limit, steps, max_steps=None):
    torch.manual_seed(seed)
    env = FairnessEnv(problem, max_steps=steps)
    state = env.reset(seed)
    agent = HybridSACDDPGAgent(env.state_dim, problem.n_p, problem.n_x, problem.project_x, config, seed)
    trace = []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 <= time_limit and env.t < (max_steps or steps):
        action = agent.act(state)
        res = env.step(action)
        agent.remember(state, action, res.reward, res.state, res.done)
        agent.learn(res.target)
        state = res.state
        trace.append((time.perf_counter() - t0, float(res.objectives.min())))
    return problem.phase(env.best_x), problem.power(env.best_p), trace
