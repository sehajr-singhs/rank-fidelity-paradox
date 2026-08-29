"""The rank-fidelity phase transition theory.

Theorem 1 (independent slack): rho_S(C, T) ~ g(r) with r = Var(S)/Var(T),
calibrated g(r) = 1 - alpha * ReLU(tanh(beta * ln r)).

Theorem 2 (dependent slack): with rho_ST = Corr(S, T), the effective ratio
is r_rho = r + 2 * rho_ST * sqrt(r) and rho_S ~ g(r_rho).
"""
from __future__ import annotations

import numpy as np
from scipy.special import erf
from scipy.integrate import quad as _quad


# Analytical calibration: exact projection of the closed-form Spearman curve
# (T ~ N(0,1), S ~ HalfNormal, Gauss-Hermite to ~1e-10) onto g(r).
# See theory_upgrade.py and theory_results.json.
ALPHA = 0.812
BETA = 0.609
KAPPA = 2.14  # asymptotic constant rho_S ~ kappa / sqrt(r)
_SQRT2 = np.sqrt(2.0)


def slack_ratio(slack: np.ndarray, truth: np.ndarray) -> float:
    """r = Var(S)/Var(T) estimated from paired samples of slack and truth."""
    slack = np.asarray(slack, dtype=float)
    truth = np.asarray(truth, dtype=float)
    var_t = np.var(truth, ddof=1)
    if var_t <= 0:
        raise ValueError("Truth has zero variance; slack ratio is undefined.")
    return float(np.var(slack, ddof=1) / var_t)


def pearson_exact(r: float | np.ndarray) -> float | np.ndarray:
    """Exact, distribution-free Pearson correlation rho_P = 1/sqrt(1 + r)
    for independent slack S perp T (any finite-variance S)."""
    r = np.asarray(r, dtype=float)
    return 1.0 / np.sqrt(1.0 + r)


def _halfnormal_cdf(x: np.ndarray, sigma: float) -> np.ndarray:
    return np.maximum(0.0, np.minimum(1.0, erf(x / (sigma * _SQRT2))))


def _spearman_sq(nodes: np.ndarray, weights: np.ndarray,
                 sigma: float) -> float:
    """12 * E[F_C(C) F_T(T)] - 3 via 2D Gauss-Hermite (T,N(0,1); S HalfNormal)."""
    ncdf = 0.5 * (1.0 + erf(nodes / _SQRT2))
    cgrid = nodes[:, None] + sigma * np.abs(nodes[None, :])
    fc = (_halfnormal_cdf(cgrid.ravel()[:, None] - nodes[None, :], sigma) @ weights)\
        .reshape(nodes.size, nodes.size)
    integrand = fc * ncdf[:, None] * weights[:, None] * weights[None, :]
    return float(12.0 * integrand.sum() - 3.0)


def spearman_exact(r: float, ng: int = 48) -> float:
    """Machine-precision Spearman rho_S(r) for the canonical non-negative-slack
    model; validated against theory_results.json (error < 1e-9 for ng=64)."""
    sigma = np.sqrt(r / (1.0 - 2.0 / np.pi))
    nodes, weights = np.polynomial.hermite_e.hermegauss(ng)
    weights = weights / np.sqrt(2.0 * np.pi)
    return _spearman_sq(nodes, weights, sigma)


def spearman_curve(r: np.ndarray, ng: int = 32) -> np.ndarray:
    return np.array([spearman_exact(float(x), ng) for x in np.asarray(r)])


def pearson_dependent(r: float, rho_st: float) -> float:
    """Exact Pearson with correlated slack (Theorem 2)."""
    r = float(r)
    num = 1.0 + rho_st * np.sqrt(max(r, 0.0))
    den = np.sqrt(max(1.0 + r + 2.0 * rho_st * np.sqrt(max(r, 0.0)), 1e-12))
    return float(num / den)


def effective_ratio(slack: np.ndarray, truth: np.ndarray) -> float:
    """r_rho = r + 2 rho_ST sqrt(r) estimated from samples."""
    slack = np.asarray(slack, dtype=float)
    truth = np.asarray(truth, dtype=float)
    r = slack_ratio(slack, truth)
    rho_st = np.corrcoef(slack, truth)[0, 1]
    return r + 2.0 * rho_st * np.sqrt(max(r, 0.0))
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
