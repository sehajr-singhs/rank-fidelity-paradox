"""The rank-fidelity phase transition theory.

Theorem 1 (independent slack): rho_S(C, T) ~ g(r) with r = Var(S)/Var(T),
calibrated g(r) = 1 - alpha * ReLU(tanh(beta * ln r)).

Theorem 2 (dependent slack): with rho_ST = Corr(S, T), the effective ratio
is r_rho = r + 2 * rho_ST * sqrt(r) and rho_S ~ g(r_rho).
"""
from __future__ import annotations

import numpy as np

# Calibrated parameters (Methods M.6: 20-point simulation, N = 500/point).
ALPHA = 0.917
BETA = 0.300


def slack_ratio(slack: np.ndarray, truth: np.ndarray) -> float:
    """r = Var(S)/Var(T) estimated from paired samples of slack and truth."""
    slack = np.asarray(slack, dtype=float)
    truth = np.asarray(truth, dtype=float)
    var_t = np.var(truth, ddof=1)
    if var_t <= 0:
        raise ValueError("Truth has zero variance; slack ratio is undefined.")
    return float(np.var(slack, ddof=1) / var_t)


def g(r: float | np.ndarray, alpha: float = ALPHA, beta: float = BETA) -> float | np.ndarray:
    """Calibrated phase-transition curve g(r)."""
    r = np.asarray(r, dtype=float)
    with np.errstate(divide="ignore"):
        return 1.0 - alpha * np.maximum(0.0, np.tanh(beta * np.log(r)))


def theorem1_predict(slack: np.ndarray, truth: np.ndarray,
                     alpha: float = ALPHA, beta: float = BETA) -> float:
    """Theorem 1 prediction of Spearman rho_S under the independence assumption."""
    return float(g(slack_ratio(slack, truth), alpha, beta))


def theorem2_predict(slack: np.ndarray, truth: np.ndarray,
                     alpha: float = ALPHA, beta: float = BETA) -> float:
    """Theorem 2 prediction using the effective ratio r_rho = r + 2 rho_ST sqrt(r)."""
    slack = np.asarray(slack, dtype=float)
    truth = np.asarray(truth, dtype=float)
    r = slack_ratio(slack, truth)
    rho_st = np.corrcoef(slack, truth)[0, 1]
    r_rho = r + 2.0 * rho_st * np.sqrt(max(r, 0.0))
    return float(g(max(r_rho, 0.0), alpha, beta))


def critical_ratio(rho_st: float = 0.0, threshold: float = 0.5) -> float:
    """r_c(rho_ST): slack ratio where rank fidelity crosses `threshold`."""
    from scipy.optimize import brentq

    def f(r):
        return g(r + 2.0 * rho_st * np.sqrt(max(r, 0.0))) - threshold

    # g decreases from 1 to (1 - alpha); safe regime r <= r_c.
    lo, hi = 1e-6, 1e4
    if f(lo) * f(hi) > 0:
        return float("inf") if f(lo) > 0 else 0.0
    return float(brentq(f, lo, hi))
