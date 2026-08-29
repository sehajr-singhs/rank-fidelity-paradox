#!/usr/bin/env python3
"""
Analytical upgrade of the rank-fidelity theory (Theorem 1 & 2).
================================================================
1. Exact Pearson result: for T with variance sigma_T^2 and INDEPENDENT slack
   S (any distribution, finite variance), the population correlation of
   C = T + S with T is EXACTLY  rho_P = 1/sqrt(1 + r),  r = Var(S)/Var(T).
   No Gaussianity required.

2. Machine-precision Spearman for the reference model
   T ~ N(0,1), S ~ HalfNormal with Var(S) = r:
   rho_S(r) = 12 * E[F_C(C) F_T(T)] - 3,  F_C = CDF of C.
   F_C(c) = E_T[F_S(c - T)] is evaluated by Gauss-Hermite over T (64 pts),
   and the outer expectation by a 64x64 Gauss-Hermite product rule.
   The half-normal CDF is clipped to 0 on the negative axis.

3. Asymptotics: rho_S(r) = kappa * r^{-1/2} + o(r^{-1/2}) as r -> inf
   (order-statistic / small-perturbation expansion); kappa read off the
   exact curve at large r.

4. Dependent slack (Theorem 2, exact Pearson version): for Cov(S,T) != 0
   with rho_ST = Corr(S,T),
   rho_P = (1 + rho_ST sqrt(r)) / sqrt(1 + r + 2 rho_ST sqrt(r)).
   Verified against correlated-Gaussian Monte Carlo.

5. alpha, beta of g(r) = 1 - alpha ReLU(tanh(beta ln r)) refit against the
   EXACT Spearman curve (no sampling noise).
"""
import json
import numpy as np
from scipy.special import erf
from scipy.optimize import least_squares

SQRT2 = np.sqrt(2.0)
SQRT2PI = np.sqrt(2.0 * np.pi)


def phi(x):
    return np.exp(-0.5 * x * x) / SQRT2PI


def halfnormal_cdf(x, sigma):
    """CDF of HalfNormal(sigma): F(x) = erf(x/(sigma sqrt2)) for x>=0, else 0."""
    return np.maximum(0.0, np.minimum(1.0, erf(x / (sigma * SQRT2))))


def _nodes_weights(ng=64):
    nodes, weights = np.polynomial.hermite_e.hermegauss(ng)
    weights = weights / SQRT2PI  # E[f(Z)] = sum_j w_j f(nodes_j), Z~N(0,1)
    return nodes, weights


def rho_S_exact(r, ng=64):
    """Machine-precision Spearman for T~N(0,1), S~HalfNormal(sigma), Var(S)=r."""
    sigma = np.sqrt(r / (1.0 - 2.0 / np.pi))
    nodes, weights = _nodes_weights(ng)
    normcdf_nodes = 0.5 * (1.0 + erf(nodes / SQRT2))  # F_T(T)

    # c values that actually arise: C = T + S = nodes_i + sigma*|nodes_j|
    cgrid = nodes[:, None] + sigma * np.abs(nodes[None, :])  # (ng, ng)

    # F_C(c) = E_T[F_S(c - T)] via Gauss-Hermite over T
    #   F_C(c) = sum_k w_k halfnormal_cdf(c - nodes_k, sigma)
    fc = (halfnormal_cdf(cgrid.ravel()[:, None] - nodes[None, :], sigma) @ weights)\
        .reshape(ng, ng)

    # E[F_C(C) F_T(T)] = sum_ij F_C(cgrid_ij) F_T(nodes_i) w_i w_j
    integrand = fc * normcdf_nodes[:, None] * weights[:, None] * weights[None, :]
    return float(12.0 * integrand.sum() - 3.0)


def g_fit(r, alpha, beta):
    return 1.0 - alpha * np.maximum(0.0, np.tanh(beta * np.log(r)))


def main():
    out = {}
    rng = np.random.RandomState(0)

    # ── 1. Exact Pearson formula (verify vs MC) ──
    r_test = np.array([0.1, 1.0, 10.0])
    pearson_exact = 1.0 / np.sqrt(1.0 + r_test)
    pearson_mc = []
    for r in r_test:
        sigma = np.sqrt(r / (1.0 - 2.0 / np.pi))
        T = rng.randn(200000)
        S = sigma * np.abs(rng.randn(200000))
        pearson_mc.append(np.corrcoef(T + S, T)[0, 1])
    pearson_err = np.max(np.abs(pearson_exact - np.array(pearson_mc)))
    print(f"Exact Pearson 1/sqrt(1+r) vs MC: max err = {pearson_err:.2e}")
    out["pearson_exact"] = pearson_exact.tolist()
    out["pearson_mc"] = [float(x) for x in pearson_mc]

    # ── 2. Exact Spearman curve over r grid ──
    # Sanity check against prior MC ground truth first
    mc_truth = {0.1: 0.950, 1.0: 0.704}
    for r, ref in mc_truth.items():
        v = rho_S_exact(r)
        print(f"  rho_S(r={r}) exact = {v:.4f} vs MC ~{ref} (delta {abs(v-ref):.3f})")

    r_grid = np.logspace(-2, 2, 41)
    rho_vals = np.array([rho_S_exact(r) for r in r_grid])
    print("exact Spearman at r=0.1,1,10,100:",
          [round(float(v), 4) for v in rho_vals[[8, 20, 30, 40]]])

    # ── 3. Asymptotics: rho_S(r) * sqrt(r) -> kappa ──
    r_big = np.logspace(2, 4, 9)
    rho_big = np.array([rho_S_exact(r) for r in r_big])
    kappa_est = float(np.mean(rho_big * np.sqrt(r_big)))
    kappa_spread = float(np.ptp(rho_big * np.sqrt(r_big)))
    print(f"asymptotic constant kappa = rho_S*sqrt(r) -> {kappa_est:.4f} "
          f"(spread {kappa_spread:.4f})")
    out["kappa_asymptotic"] = kappa_est
    out["kappa_spread"] = kappa_spread

    # ── 4. Dependent-slack exact Pearson (verify vs MC) ──
    dep_exact, dep_mc = [], []
    for rho_st in [-0.6, 0.0, 0.6]:
        r = 1.0
        formula = (1.0 + rho_st * np.sqrt(r)) / np.sqrt(1.0 + r + 2.0 * rho_st * np.sqrt(r))
        dep_exact.append(formula)
        # MC: T~N(0,1), S = rho_st*T + sqrt(1-rho_st^2)*Z, rescale to Var(S)=r
        T = rng.randn(300000)
        Z = rng.randn(300000)
        Sraw = rho_st * T + np.sqrt(1.0 - rho_st ** 2) * Z
        S = Sraw / np.std(Sraw) * np.sqrt(r)
        dep_mc.append(np.corrcoef(T + S, T)[0, 1])
    dep_err = np.max(np.abs(np.array(dep_exact) - np.array(dep_mc)))
    print(f"Dependent-slack exact Pearson vs MC: max err = {dep_err:.2e}")
    out["dependent_pearson"] = {"exact": [float(x) for x in dep_exact],
                                "mc": [float(x) for x in dep_mc]}

    # ── 5. Refit alpha, beta against EXACT curve ──
    def resid(p):
        return g_fit(r_grid, p[0], p[1]) - rho_vals

    sol = least_squares(resid, x0=[0.9, 0.3], bounds=([0.5, 0.05], [1.0, 1.0]))
    alpha, beta = float(sol.x[0]), float(sol.x[1])
    mae = float(np.mean(np.abs(resid(sol.x))))
    max_err = float(np.max(np.abs(resid(sol.x))))
    print(f"refit (exact curve): alpha = {alpha:.4f}, beta = {beta:.4f}, "
          f"MAE = {mae:.4f}, max err = {max_err:.4f}")
    out["calibrated"] = {"alpha": alpha, "beta": beta, "mae": mae, "max_err": max_err,
                         "old_alpha": 0.917, "old_beta": 0.300}
    out["r_grid"] = r_grid.tolist()
    out["rho_exact"] = rho_vals.tolist()

    # ── Theorem 1 prediction quality on the exact curve ──
    pred = g_fit(r_grid, alpha, beta)
    out["thm1_pred"] = pred.tolist()
    out["transition_r1"] = {"rho_S_at_r1": rho_S_exact(1.0),
                            "pearson_at_r1": float(1.0 / np.sqrt(2.0))}

    with open("theory_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved theory_results.json")


if __name__ == "__main__":
    main()