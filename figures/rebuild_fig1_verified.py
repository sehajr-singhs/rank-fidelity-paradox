"""Regenerate fig1_goodhart from verified Kaggle v10 results."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 9,
    "axes.titlesize": 9, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "lines.linewidth": 1.0, "axes.linewidth": 0.5,
})
CERT = "#2166ac"; PGD = "#b2182b"

res = json.load(open("kaggle_v10_out/results.json"))
gh = res["goodhart"]
rf = res["rank"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))

# Panel a: Goodhart sweep (verified)
iw = [r["iw"] for r in gh]
cert = [r["cert"] for r in gh]
pgd = [r["pgd"] for r in gh]
ax1.plot(iw, cert, "o-", color=CERT, ms=4, label="IBP certified accuracy")
ax1.plot(iw, pgd, "s-", color=PGD, ms=4, label="PGD robust accuracy")
ax1.set_xscale("log")
ax1.set_xlabel("IBP regularisation weight $\\lambda$")
ax1.set_ylabel("Accuracy")
ax1.legend(frameon=False, loc="lower right")
ax1.set_title("(a) Goodhart effect, CIFAR-10 MLPs", fontweight="bold")

# Panel b: rank fidelity scatter (verified)
certs = np.array([r["cert"] for r in rf])
pgds = np.array([r["pgd"] for r in rf])
rho, pval = spearmanr(certs, pgds)
ax2.scatter(certs, pgds, c=PGD, alpha=0.6, s=30, edgecolors="white", linewidth=0.5)
lims = [min(certs.min(), pgds.min()) - 0.02, max(certs.max(), pgds.max()) + 0.02]
ax2.plot(lims, lims, "--", color="gray", alpha=0.5, label="$\\rho_S = 1$")
z = np.polyfit(certs, pgds, 1)
xl = np.linspace(lims[0], lims[1], 100)
ax2.plot(xl, np.polyval(z, xl), "-", color="#d73027", alpha=0.7,
         label=f"$\\rho_S = {rho:.2f}$")
ax2.set_xlabel("IBP certified accuracy")
ax2.set_ylabel("PGD robust accuracy")
ax2.set_xlim(lims); ax2.set_ylim(lims)
ax2.legend(frameon=False, loc="lower right")
ax2.set_title(f"(b) Rank fidelity, {len(rf)} models", fontweight="bold")
ax2.text(0.05, 0.95, f"p = {pval:.3f}", transform=ax2.transAxes,
         fontsize=7, verticalalignment="top", color="gray")

plt.tight_layout()
plt.savefig("figures/fig1_goodhart.pdf")
plt.savefig("figures/fig1_goodhart.png")
print(f"Saved fig1_goodhart (rho={rho:.3f}, p={pval:.3f})")