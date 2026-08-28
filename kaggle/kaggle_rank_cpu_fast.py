#!/usr/bin/env python3
"""
Rank-Fidelity Paradox — CIFAR-10 IBP experiment (Kaggle CPU, fast version).
60 MLPs (8 Goodhart sweep + 52 rank fidelity), 6K train / 1K test, 10 epochs.
Checkpoints after every model. Designed to finish well within Kaggle's 12h CPU limit.
"""
import json, time, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from scipy.stats import spearmanr

OUT = "/kaggle/working/results.json"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {dev}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

torch.set_num_threads(4)

tf_t = transforms.Compose([transforms.RandomCrop(32, 4), transforms.RandomHorizontalFlip(), transforms.ToTensor()])
tf_v = transforms.Compose([transforms.ToTensor()])

DATA_ROOT = "/kaggle/input/cifar10" if os.path.exists("/kaggle/input/cifar10") else "./data"
print(f"Data root: {DATA_ROOT}")
tr = Subset(datasets.CIFAR10(DATA_ROOT, True, download=not os.path.exists(f"{DATA_ROOT}/cifar-10-batches-py"), transform=tf_t),
            np.random.RandomState(42).choice(50000, 6000, replace=False))
va = Subset(datasets.CIFAR10(DATA_ROOT, False, download=not os.path.exists(f"{DATA_ROOT}/cifar-10-batches-py"), transform=tf_v),
            np.random.RandomState(42).choice(10000, 1000, replace=False))
print(f"Train: {len(tr)}, Val: {len(va)}")


class MLP(nn.Module):
    def __init__(self, widths, d=0.0):
        super().__init__()
        D = [3072] + widths + [10]
        self.l = nn.ModuleList([nn.Linear(D[i], D[i + 1]) for i in range(len(D) - 1)])
        self.nl = len(self.l)
        self.d = nn.Dropout(d) if d > 0 else None

    def forward(self, x):
        h = x.view(x.size(0), -1)
        for i, L in enumerate(self.l):
            h = L(h)
            if i < self.nl - 1:
                h = F.relu(h, True)
                if self.d:
                    h = self.d(h)
        return h


def ibp(m, x, e):
    lb = (x - e).view(x.size(0), -1)
    ub = (x + e).view(x.size(0), -1)
    for i, L in enumerate(m.l):
        w, b = L.weight, L.bias
        mid = lb @ w.T + b
        rad = ((ub - lb) / 2) @ w.abs().T
        lb, ub = mid - rad, mid + rad
        if i < m.nl - 1:
            lb, ub = torch.relu(lb), torch.relu(ub)
    return lb


def ev_cert(m, l, e):
    m.eval(); c = t = 0
    with torch.no_grad():
        for x, y in l:
            x, y = x.to(dev), y.to(dev)
            try:
                c += (ibp(m, x, e).argmax(1) == y).sum().item()
            except Exception:
                pass
            t += len(y)
    return c / max(t, 1)


def ev_pgd(m, l, e, s=10, a=0.008):
    m.eval(); c = t = 0
    for x, y in l:
        x, y = x.to(dev), y.to(dev)
        xa = x.clone().detach()
        for _ in range(s):
            xa.requires_grad_(True)
            g = torch.autograd.grad(F.cross_entropy(m(xa), y), xa)[0]
            xa = (xa + a * g.sign()).clamp(x - e, x + e).clamp(0, 1).detach()
        with torch.no_grad():
            c += (m(xa).argmax(1) == y).sum().item()
        t += len(y)
    return c / max(t, 1)


def ev_clean(m, l):
    m.eval(); c = t = 0
    with torch.no_grad():
        for x, y in l:
            x, y = x.to(dev), y.to(dev)
            c += (m(x).argmax(1) == y).sum().item()
            t += len(y)
    return c / max(t, 1)


def train_one(w, iw, lr, se, dp=0.0, ep=10):
    torch.manual_seed(se); np.random.seed(se)
    m = MLP(w, dp).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ep)
    tl = DataLoader(tr, 256, shuffle=True, num_workers=0)
    vl = DataLoader(va, 500, num_workers=0)
    e = 8 / 255.
    t0 = time.time()
    ramp = max(1, ep // 2)  # ramp IBP weight + epsilon over first half of training
    for ep_i in range(ep):
        w_eff = iw * min(1.0, ep_i / ramp)
        e_tr = e * min(1.0, ep_i / ramp)
        m.train()
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(m(x), y)
            if iw > 0 and w_eff > 0:
                try:
                    n = min(64, len(y))
                    lb = ibp(m, x[:n], e_tr)
                    loss = loss + w_eff * (-lb[range(n), y[:n]].mean())
                except Exception:
                    pass
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sch.step()
    return {"w": str(w), "iw": float(iw), "lr": float(lr), "se": se, "dp": float(dp),
            "clean": round(ev_clean(m, vl), 4), "cert": round(ev_cert(m, vl, e), 4),
            "pgd": round(ev_pgd(m, vl, e), 4), "ts": round(time.time() - t0, 1),
            "np": sum(p.numel() for p in m.parameters())}


results = {"goodhart": [], "rank": []}
if os.path.exists(OUT):
    try:
        results = json.load(open(OUT))
        print(f"Resuming: {len(results['goodhart'])} goodhart, {len(results['rank'])} rank done")
    except Exception:
        pass

print("\n" + "=" * 60)
print("PART 1: Goodhart Sweep (8 models)")
print("=" * 60)
for iw in [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
    if any(r["iw"] == iw and r["w"] == "[256, 128]" for r in results["goodhart"]):
        continue
    r = train_one([256, 128], iw, 1e-3, 42)
    results["goodhart"].append(r)
    json.dump(results, open(OUT, "w"), indent=2)
    print(f"  iw={iw:5.1f} c={r['clean']:.3f} cert={r['cert']:.3f} pgd={r['pgd']:.3f}")

print("\n" + "=" * 60)
print("PART 2: Rank Fidelity (52 models)")
print("=" * 60)
rng = np.random.RandomState(123)
wc = [[64], [128], [256], [128, 64], [256, 128], [256, 64], [512, 256]]
done_seeds = {r["se"] for r in results["rank"]}
for i in range(52):
    se = 1000 + i
    if se in done_seeds:
        continue
    w = list(wc[rng.choice(len(wc))])
    iw = rng.uniform(0.0, 20.0)
    lr = rng.choice([5e-4, 1e-3, 2e-3])
    dp = rng.choice([0.0, 0.1, 0.2])
    r = train_one(w, iw, lr, se, dp)
    results["rank"].append(r)
    json.dump(results, open(OUT, "w"), indent=2)
    if (i + 1) % 8 == 0:
        certs = [r_["cert"] for r_ in results["rank"]]
        pgds = [r_["pgd"] for r_ in results["rank"]]
        rho, pv = spearmanr(certs, pgds)
        print(f"  [{i+1}/52] rho={rho:.3f}  p={pv:.4f}")

certs = np.array([r["cert"] for r in results["rank"]])
pgds = np.array([r["pgd"] for r in results["rank"]])
rho, pv = spearmanr(certs, pgds)
inv = sum((certs[i] - certs[j]) * (pgds[i] - pgds[j]) < 0 for i in range(len(certs)) for j in range(i + 1, len(certs)))
npairs = len(certs) * (len(certs) - 1) // 2

print("\n" + "=" * 60)
print(f"RESULTS: {len(results['rank'])} models")
print(f"  Spearman(cert,pgd): {rho:.4f} (p={pv:.2e})")
print(f"  Inversions: {inv}/{npairs} ({100*inv/npairs:.1f}%)")
print(f"  Cert: [{certs.min():.4f},{certs.max():.4f}] std={certs.std():.4f}")
print(f"  PGD:  [{pgds.min():.4f},{pgds.max():.4f}] std={pgds.std():.4f}")

results["summary"] = {
    "n": len(results["rank"]),
    "spearman": {"rho": round(float(rho), 6), "pval": round(float(pv), 10)},
    "cert_stats": {"min": round(float(certs.min()), 4), "max": round(float(certs.max()), 4),
                   "std": round(float(certs.std()), 4), "mean": round(float(certs.mean()), 4)},
}
json.dump(results, open(OUT, "w"), indent=2)
print(f"\nSaved {OUT}")
print("DONE!")