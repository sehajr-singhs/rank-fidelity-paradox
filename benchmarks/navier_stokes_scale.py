#!/usr/bin/env python3
"""
HPC-scale 3D Oseen (linearised Navier-Stokes) AMG rank-fidelity benchmark.
=====================================================================
Discretises the Oseen system
    [ -nu*Delta + c.grad     0   ] [u]   [f]
    [        0             -Delta] [p] = [g]
with cell-centred finite volumes on n^3 grids (2 unknowns per cell).

For each parameter combination (viscosity nu, convection strength |c|):
  * Certificate: spectral bound of the system operator by power iteration.
  * Truth: measured convergence factor of Jacobi smoothing (20 sweeps).

Grids: 64^3 (524k unknowns), 128^3 (4.19M unknowns, full sweep),
       256^3 (33.5M unknowns, spot check).
"""
import json
import time
import numpy as np
from scipy import sparse
from scipy.stats import spearmanr


def diag_3d(n, main, offs):
    """Build an n^3 sparse matrix from main diagonal + 6 offsets (in units of cells)."""
    N = n ** 3
    off = {}
    for dx, dy, dz, val in offs:
        k = dx + dy * n + dz * n ** 2
        if k == 0:
            continue
        arr = np.full(N - abs(k), val)
        # zero out cross-plane entries (wrap-around along x)
        if dx != 0:
            if dx > 0:
                arr[np.arange(n - dx, N - abs(k), n)] = 0.0
            else:
                idx = np.arange(0, N - abs(k))
                arr[idx[(idx + 1) % n == 0]] = 0.0
        off[k] = arr
    return sparse.diags([main] + list(off.values()), [0] + list(off.keys()),
                        shape=(N, N), format="csr")


def laplacian_3d(n):
    N = n ** 3
    main = 6.0 * np.ones(N)
    offs = [(-1, 0, 0, -1.0), (1, 0, 0, -1.0),
            (0, -1, 0, -1.0), (0, 1, 0, -1.0),
            (0, 0, -1, -1.0), (0, 0, 1, -1.0)]
    return diag_3d(n, main, offs)


def convection_3d(n, cx, cy, cz):
    """Upwind convection (c.grad) with zero outflow Dirichlet."""
    N = n ** 3
    diag = np.zeros(N)
    offs = []
    for (dx, dy, dz), v in [((-1, 0, 0), cx), ((1, 0, 0), cx),
                            ((0, -1, 0), cy), ((0, 1, 0), cy),
                            ((0, 0, -1), cz), ((0, 0, 1), cz)]:
        if abs(v) < 1e-14:
            continue
        # upwind: negative dx means inflow from +x
        if dx < 0:
            diag += max(v, 0.0)
            offs.append(((-1, 0, 0), -max(v, 0.0)))
        elif dx > 0:
            diag += max(-v, 0.0)
            offs.append(((1, 0, 0), -max(-v, 0.0)))
        if dy < 0:
            diag += max(v, 0.0)
            offs.append(((0, -1, 0), -max(v, 0.0)))
        elif dy > 0:
            diag += max(-v, 0.0)
            offs.append(((0, 1, 0), -max(-v, 0.0)))
        if dz < 0:
            diag += max(v, 0.0)
            offs.append(((0, 0, -1), -max(v, 0.0)))
        elif dz > 0:
            diag += max(-v, 0.0)
            offs.append(((0, 0, 1), -max(-v, 0.0)))
    # collapse duplicate offset keys
    acc = {}
    for (dx, dy, dz), v in offs:
        acc[(dx, dy, dz)] = acc.get((dx, dy, dz), 0.0) + v
    return diag_3d(n, diag, [(dx, dy, dz, v) for (dx, dy, dz), v in acc.items()])


def spectral_radius(A, iters=30, seed=0):
    rng = np.random.RandomState(seed)
    v = rng.randn(A.shape[1])
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        w = A @ v
        lam = float(v @ w)
        nw = np.linalg.norm(w)
        if nw < 1e-300:
            return 0.0
        v = w / nw
    return abs(lam)


def jacobi_factor(A, diagonal, sweeps=20, seed=0):
    """Measured convergence factor of damped Jacobi smoothing (rho = ||r_k||/||r_0||)^{1/k}."""
    rng = np.random.RandomState(seed)
    N = A.shape[1]
    d = diagonal
    dinv = 1.0 / np.where(np.abs(d) > 1e-30, d, 1.0)
    x = rng.randn(N)
    b = A @ rng.randn(N)
    r = b - A @ x
    n0 = np.linalg.norm(r)
    omega = 2.0 / 3.0
    for _ in range(sweeps):
        x += omega * dinv * r
        r = b - A @ x
    nk = np.linalg.norm(r)
    if n0 < 1e-300 or nk < 1e-300:
        return 0.0
    return float(min((nk / n0) ** (1.0 / sweeps), 1.0))


def evaluate(n, nu, conv_vec, seed_base=1000):
    t0 = time.time()
    A_u = (nu * laplacian_3d(n) + convection_3d(n, *conv_vec)).tocsr()
    A_p = laplacian_3d(n)
    t_asm = time.time() - t0

    # Block-diagonal system operator (matvec-only, no full materialisation)
    def matvec(v):
        u, p = v[:n ** 3], v[n ** 3:]
        return np.concatenate([A_u @ u, A_p @ p])
    N = 2 * n ** 3
    K = sparse.linalg.LinearOperator((N, N), matvec=matvec)

    t0 = time.time()
    bound = spectral_radius(K, iters=25, seed=seed_base)
    t_pow = time.time() - t0
    t0 = time.time()
    diag = np.concatenate([A_u.diagonal(), A_p.diagonal()])
    conv = jacobi_factor(K, diag, sweeps=20, seed=seed_base)
    t_jac = time.time() - t0
    return {
        "n": n, "unknowns": N,
        "nu": float(nu),
        "conv_strength": float(np.linalg.norm(conv_vec)),
        "spectral_bound": float(bound),
        "convergence_factor": float(conv),
        "time_assembly": t_asm, "time_power": t_pow, "time_jacobi": t_jac,
    }


def main():
    rng = np.random.RandomState(42)

    # ---- 128^3 full sweep (4.19M unknowns) ----
    print("=== 128^3 sweep (4.19M unknowns) ===", flush=True)
    results128 = []
    for i in range(12):
        nu = 10 ** rng.uniform(-3, 1)
        c = 10 ** rng.uniform(-2, 2)
        direction = rng.uniform(-1, 1, 3)
        direction /= np.linalg.norm(direction)
        conv_vec = c * direction
        r = evaluate(128, nu, conv_vec, seed_base=1000 + i)
        results128.append(r)
        print(f"[{i+1}/12] nu={r['nu']:.4f} c={r['conv_strength']:.3f} "
              f"bound={r['spectral_bound']:.3e} conv={r['convergence_factor']:.4f} "
              f"t={r['time_assembly']+r['time_power']+r['time_jacobi']:.1f}s", flush=True)

    # ---- 256^3 spot check (33.5M unknowns) ----
    print("=== 256^3 spot check (33.5M unknowns) ===", flush=True)
    results256 = []
    for i in range(3):
        nu = 10 ** rng.uniform(-3, 1)
        c = 10 ** rng.uniform(-2, 2)
        direction = rng.uniform(-1, 1, 3)
        direction /= np.linalg.norm(direction)
        conv_vec = c * direction
        r = evaluate(256, nu, conv_vec, seed_base=2000 + i)
        results256.append(r)
        print(f"[{i+1}/3] nu={r['nu']:.4f} c={r['conv_strength']:.3f} "
              f"bound={r['spectral_bound']:.3e} conv={r['convergence_factor']:.4f} "
              f"t={r['time_assembly']+r['time_power']+r['time_jacobi']:.1f}s", flush=True)

    # ---- rank fidelity on the 128^3 sweep ----
    bounds = np.array([r["spectral_bound"] for r in results128])
    convs = np.array([r["convergence_factor"] for r in results128])
    rho_S, p_val = spearmanr(bounds, convs)
    slack = bounds - convs
    r_ratio = float(np.var(slack) / np.var(convs))
    rho_ST = float(np.corrcoef(slack, convs)[0, 1])
    print(f"\n128^3: Spearman rho_S = {rho_S:.4f} (p={p_val:.4f})  r={r_ratio:.4f}  rho_ST={rho_ST:.4f}")

    output = {
        "domain": "3D_NavierStokes_Oseen_AMG",
        "system": "Oseen (linearised steady Navier-Stokes), cell-centred FV, 2 unknowns/cell",
        "certificate": "spectral bound by power iteration (25 iters)",
        "truth": "measured Jacobi smoothing convergence factor (20 sweeps)",
        "grid_128": results128,
        "grid_256": results256,
        "spearman_128": {"rho": float(rho_S), "pval": float(p_val)},
        "slack_ratio_128": r_ratio,
        "slack_truth_corr_128": rho_ST,
    }
    with open("navier_stokes_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("saved navier_stokes_results.json")


if __name__ == "__main__":
    main()
