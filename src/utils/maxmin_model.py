import numpy as np


def make_system(L, N, K=4, M=4, P_max_dBm=15.0, noise_dBm=-104.0, thickness_wavelengths=5.0):
    wavelength = 3e8 / 28e9
    spacing_element = 0.5 * wavelength
    spacing_antenna = 0.5 * wavelength
    thickness = thickness_wavelengths * wavelength
    side = int(round(np.sqrt(N)))
    d_layer = thickness / L
    index = np.arange(N)
    x = index % side + 1
    z = index // side + 1
    centre = (1 + side) / 2
    antenna = np.arange(1, M + 1)
    distance = np.sqrt(d_layer ** 2 + ((x - centre) * spacing_element)[:, None] ** 2
                       + (((z - centre) * spacing_element)[:, None]
                          - ((antenna - (1 + M) / 2) * spacing_antenna)[None, :]) ** 2)
    W_T_1 = wavelength / (4 * np.pi * distance) * np.exp(-2j * np.pi * distance / wavelength)
    same_layer = np.sqrt((x[:, None] - x[None, :]) ** 2 + (z[:, None] - z[None, :]) ** 2) * spacing_element
    d = np.sqrt(d_layer ** 2 + same_layer ** 2)
    W_T = (spacing_element ** 2 * (d_layer / d) / d * (1 / (2 * np.pi * d) - 1j / wavelength)
           * np.exp(2j * np.pi * d / wavelength))
    correlation = np.sinc(2 * same_layer / wavelength)
    pathloss = 1e-3 * np.sqrt((10 - thickness) ** 2 + (10 * np.arange(K)) ** 2) ** (-3)
    Pt = 10 ** (P_max_dBm / 10) * 1e-3
    sigma2 = 10 ** (noise_dBm / 10) * 1e-3
    return W_T_1, W_T, correlation, pathloss, Pt, sigma2


def make_realizations(L, N, MonteCarloStep, K=4, seed=2026):
    W_T_1, W_T, correlation, pathloss, Pt, sigma2 = make_system(L, N, K)
    values, vectors = np.linalg.eigh(correlation)
    root = (vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.T
    rng = np.random.default_rng([seed, L, N])
    white = np.sqrt(0.5) * (rng.standard_normal((MonteCarloStep, K, N))
                            + 1j * rng.standard_normal((MonteCarloStep, K, N)))
    h = np.sqrt(pathloss)[None, :, None] * (white @ root.T)
    phases = np.exp(1j * rng.uniform(0.0, 2 * np.pi, (MonteCarloStep, N, L)))
    return W_T_1, W_T, h.conj(), phases, Pt, sigma2
