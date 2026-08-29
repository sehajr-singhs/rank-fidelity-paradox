import time
import numpy as np
from freegs import equilibrium, boundary, jtor, picard, control
from freegs.machine import TestTokamak

def run(Ip=2e5, p0=1e3, fvac=2.0, nx=65, ny=65, xpts=None, seed_amp=1.0):
    tokamak = TestTokamak()
    for label, coil in tokamak.coils:
        coil.current = 0.0
    if xpts is None:
        xpts = [(1.1, -0.6), (1.1, 0.6)]
    eq = equilibrium.Equilibrium(
        tokamak=tokamak, Rmin=0.1, Rmax=2.0, Zmin=-1.0, Zmax=1.0,
        nx=nx, ny=ny, boundary=boundary.freeBoundary,
    )
    bump = seed_amp * np.exp(-((eq.R - 1.2) ** 2) / 0.08 - (eq.Z) ** 2 / 0.12)
    eq._updatePlasmaPsi(bump)
    profiles = jtor.ConstrainPaxisIp(eq, p0, Ip, fvac)
    constrain = control.constrain(xpoints=xpts, isoflux=[(xpts[0][0], xpts[0][1], xpts[1][0], xpts[1][1])])
    picard.solve(eq, profiles, constrain=constrain, show=False)
    return eq

for Ip in [1e5, 2e5, 5e5]:
    try:
        t0 = time.time()
        eq = run(Ip=Ip)
        psi = eq.psi()
        print(f"Ip={Ip:.0e}: OK t={time.time()-t0:.1f}s psi[{psi.min():.4f},{psi.max():.4f}] w_th={eq.w_th():.1f} beta_p={eq.poloidalBeta():.3f} li1={eq.internalInductance1():.3f} kappa={eq.elongation():.2f} delta={eq.triangularity():.2f} Rax={eq.Rmagnetic():.3f}")
    except Exception as e:
        print(f"Ip={Ip:.0e}: FAIL {type(e).__name__}: {str(e)[:80]}")
