#!/usr/bin/env python3
"""
Real free-boundary Grad-Shafranov equilibrium benchmark (FreeGS 0.8.2).
=======================================================================
Replaces the synthetic tokamak proxy with genuine free-boundary equilibrium
solves using the open-source FreeGS solver, the same class of free-boundary
equilibrium solver used in EFIT/CHEASE-style reconstruction pipelines.

Design: a designer varies the plasma configuration (plasma current Ip,
pressure on axis p0, target shaping via X-point locations zx) and must
decide whether a cheap equilibrium scoping solve can be trusted for
selection.  For each configuration:

  * Certificate C: stored plasma energy from a TRUNCATED 17x17 Picard solve
    (4 iterations, ~15-25x cheaper than the converged reference).
  * Truth T: stored plasma energy of the CONVERGED 65x65 free-boundary
    equilibrium.

Both quantities are the same physical observable (plasma stored energy), so
the rank-fidelity question is well posed: does the cheap certificate rank
configurations faithfully relative to the expensive converged solve?
"""
import json
import os
import time
import numpy as np
from scipy.stats import spearmanr
from freegs import equilibrium, boundary, jtor, picard, control
from freegs.machine import TestTokamak


def solve_config(Ip, p0, zx, nx, maxits):
    tokamak = TestTokamak()
    for label, coil in tokamak.coils:
        coil.current = 0.0
    xpts = [(1.1, -zx), (1.1, zx)]
    eq = equilibrium.Equilibrium(
        tokamak=tokamak,
        Rmin=0.1, Rmax=2.0, Zmin=-1.0, Zmax=1.0,
        nx=nx, ny=nx,
        boundary=boundary.freeBoundary,
    )
    bump = np.exp(-((eq.R - 1.2) ** 2) / 0.08 - (eq.Z) ** 2 / 0.12)
    eq._updatePlasmaPsi(bump)
    profiles = jtor.ConstrainPaxisIp(eq, p0, Ip, 2.0)
    constrain = control.constrain(
        xpoints=xpts,
        isoflux=[(xpts[0][0], xpts[0][1], xpts[1][0], xpts[1][1])],
    )
    converged = True
    try:
        picard.solve(eq, profiles, constrain=constrain, show=False, maxits=maxits)
    except RuntimeError:
        converged = False
    return eq, converged


def evaluate_config(Ip, p0, zx):
    eq_fine, conv_fine = solve_config(Ip, p0, zx, 65, 40)
    w_fine = float(eq_fine.w_th())
    eq_coarse, conv_coarse = solve_config(Ip, p0, zx, 17, 4)
    w_coarse = float(eq_coarse.w_th())
    return {
        "Ip": float(Ip),
        "p0": float(p0),
        "zx": float(zx),
        "certificate": w_coarse,
        "truth": w_fine,
        "slack": w_coarse - w_fine,
        "fine_converged": bool(conv_fine),
        "coarse_converged": bool(conv_coarse),
        "beta_p": float(eq_fine.poloidalBeta()),
        "kappa": float(eq_fine.elongation()),
        "delta": float(eq_fine.triangularity()),
        "li1": float(eq_fine.internalInductance1()),
        "R_axis": float(eq_fine.Rmagnetic()),
    }


def main():
    rng = np.random.RandomState(7)
    n = 12
    Ips = 10 ** rng.uniform(np.log10(0.8e5), np.log10(3.0e5), n)
    p0s = 10 ** rng.uniform(np.log10(0.6e3), np.log10(2.2e3), n)
    zxs = rng.uniform(0.40, 0.80, n)

    results = []
    t0 = time.time()
    for i in range(n):
        try:
            r = evaluate_config(Ips[i], p0s[i], zxs[i])
            results.append(r)
            print(f"[{i+1}/{n}] Ip={r['Ip']/1e5:.2f}e5 p0={r['p0']:.0f} zx={r['zx']:.2f} "
                  f"C={r['certificate']:7.1f} T={r['truth']:7.1f} slack={r['slack']:+8.1f} "
                  f"({r['slack']/r['truth']*100:+.1f}%)", flush=True)
            with open("tokamak_results_partial.json", "w") as f:
                json.dump({"results": results}, f)
        except Exception as e:
            print(f"[{i+1}/{n}] FAIL {type(e).__name__}: {str(e)[:70]}", flush=True)

    if os.path.exists("tokamak_results_partial.json"):
        os.remove("tokamak_results_partial.json")

    certs = np.array([r["certificate"] for r in results])
    truths = np.array([r["truth"] for r in results])
    slack = np.array([r["slack"] for r in results])

    rho_S, p_val = spearmanr(certs, truths)
    r_ratio = float(np.var(slack) / np.var(truths))
    rho_ST = float(np.corrcoef(slack, truths)[0, 1])

    regime = ("SAFE" if rho_S > 0.9 else "MARGINAL" if rho_S > 0.5
              else "UNSAFE" if rho_S > 0 else "ANTI-RANKING")
    print(f"\n=== TOKAMAK (FreeGS real free-boundary solver) ===")
    print(f"configs: {len(results)}   fine converged: {sum(r['fine_converged'] for r in results)}/{len(results)}")
    print(f"Spearman rho_S = {rho_S:.4f} (p = {p_val:.4f})")
    print(f"slack ratio r = {r_ratio:.4f}   rho_ST = {rho_ST:.4f}")
    print(f"regime: {regime}")

    output = {
        "domain": "tokamak_freegs",
        "solver": "FreeGS 0.8.2 free-boundary Grad-Shafranov (Picard iteration, shape control)",
        "certificate": "truncated coarse-grid (17x17, 4 Picard iters) equilibrium stored energy (~15-25x cheaper)",
        "truth": "converged fine-grid (65x65) equilibrium stored energy",
        "n_configs": len(results),
        "spearman_rho": float(rho_S),
        "p_value": float(p_val),
        "slack_ratio": r_ratio,
        "slack_truth_corr": rho_ST,
        "regime": regime,
        "results": results,
        "elapsed_s": time.time() - t0,
    }
    with open("tokamak_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"saved tokamak_results.json ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
