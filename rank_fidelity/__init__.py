"""
rank-fidelity: when is it safe to optimise against a certificate?

Given a certificate C (a bound, C >= T) and a truth functional T over a
parametric family F_theta, this package computes the rank fidelity
rho_S = Spearman(C, T), the slack ratio r = Var(S)/Var(T), and applies
the phase-transition theory: rank fidelity is safe when r <= 1 and
degrades predictably when r > 1.
"""
from .diagnostic import Diagnostic
from .theory import theorem1_predict, theorem2_predict, g, slack_ratio
from .stats import bootstrap_ci, permutation_test, sample_size_required, spearman

__version__ = "0.1.0"

__all__ = [
    "Diagnostic",
    "theorem1_predict",
    "theorem2_predict",
    "g",
    "slack_ratio",
    "bootstrap_ci",
    "permutation_test",
    "sample_size_required",
    "spearman",
]
