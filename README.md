# rank-fidelity

**When is it safe to optimise against a certificate?**

A certificate `C` is a bound: `C(f) >= T(f)` for every design `f` in a family,
where `T` is the true objective. Certificates are increasingly used not just
to *verify* designs but to *optimise* over them — picking the AMG
preconditioner with the lowest certified bound, training the network with the
highest certified accuracy, choosing the certified-optimal design. That use
presupposes *rank fidelity*: that the certificate's ranking of designs matches
the truth's ranking.

This package measures rank fidelity and applies the phase-transition theory
from *"Rank fidelity determines when certified optimisation is safe"* (Singh,
2026). Rank fidelity is governed by a single dimensionless quantity — the
**slack ratio**

```
r = Var(S) / Var(T),   S = C - T
```

with a sharp phase transition at `r ~ 1`: for `r <= 1` the certificate's
ranking is faithful, for `r > 1` it degrades predictably according to

```
rho_S(C, T) ~ g(r) = 1 - alpha * ReLU(tanh(beta * ln r)),
```

with calibrated `alpha = 0.917`, `beta = 0.300` (Methods M.6 of the paper).

## Install

```bash
pip install rank-fidelity
```

or from source:

```bash
git clone https://github.com/sehajrsingh/rank-fidelity-paradox
cd rank-fidelity-paradox
pip install .
```

## Quick start

```python
from rank_fidelity import Diagnostic, theorem1_predict

# certificate and truth are callables over a family of designs
def certificate(f):  return certified_bound(f)
def truth(f):        return measured_quality(f)

designs = [family(theta) for theta in thetas]
result = Diagnostic(certificate, truth).run(designs)
print(result.summary())
# n=52  rho_S=0.368 (p=0.0073)  r=0.41  rho_ST=-0.31
# regime: transition -> restrict to <= 10 candidates
```

## The Design Rule

1. **Sample** `N >= 30 (1 - rho_ST)^-1` designs from the family.
2. **Evaluate** `C(f_i)` and `T(f_i)`.
3. **Diagnose** `rho_S = Spearman(C, T)`.
4. **Act**:
   - `rho_S > 0.9` — descend against the certificate safely;
   - `0.5 < rho_S < 0.9` — restrict to ≤ 10 candidates;
   - `rho_S < 0.5` — the certificate is uninformative; use a different method.

## Reproducing the paper's headline result

The CIFAR-10 rank-fidelity experiment (52 MLPs, Spearman `rho_S = 0.368`,
`p = 0.007`) was produced on Kaggle kernel
[`sehajrsingh/rank-fidelity-cpu-v10`](https://www.kaggle.com/code/sehajrsingh/rank-fidelity-cpu-v10).
Per-model certified and robust accuracy are committed in
[`results/cifar10_verified_results.json`](results/cifar10_verified_results.json).

## License

MIT.
