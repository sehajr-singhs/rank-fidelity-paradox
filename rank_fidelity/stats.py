"""Statistical utilities for the rank-fidelity diagnostic."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def spearman(x, y):
    """Spearman rank correlation with two-sided p-value."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return spearmanr(x, y)


def bootstrap_ci(x, y, n_resamples: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Bootstrap confidence interval for Spearman rho_S."""
    rng = np.random.RandomState(seed)
    n = len(x)
    rhos = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        rhos[i] = spearmanr(np.asarray(x)[idx], np.asarray(y)[idx]).statistic
    lo = np.percentile(rhos, 100 * alpha / 2)
    hi = np.percentile(rhos, 100 * (1 - alpha / 2))
    return float(lo), float(hi)


def permutation_test(x, y, n_permutations: int = 10000, seed: int = 0):
    """Two-sided permutation test of rho_S against the null of no association.

    Returns (p_value, null_mean, observed).
    """
    rng = np.random.RandomState(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    obs = spearmanr(x, y).statistic
    count = 0
    for _ in range(n_permutations):
        yp = rng.permutation(y)
        r = spearmanr(x, yp).statistic
        if abs(r) >= abs(obs):
            count += 1
    return float((count + 1) / (n_permutations + 1)), float(count / n_permutations), float(obs)


def sample_size_required(rho_st: float = 0.0, base: int = 30) -> int:
    """N >= base * (1 - rho_ST)^-1 (Corollary 1)."""
    denom = 1.0 - rho_st
    if denom <= 0:
        return base
    return int(np.ceil(base / denom))
