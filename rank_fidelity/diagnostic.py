"""The rank-fidelity Diagnostic implementing the Design Rule."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .stats import bootstrap_ci, permutation_test, sample_size_required, spearman
from .theory import slack_ratio, theorem1_predict, theorem2_predict, g


@dataclass
class DiagnosticResult:
    n: int
    rho_S: float
    p_value: float
    r: float
    rho_ST: float
    cert_ci: tuple
    theorem1_rho: float
    theorem2_rho: float
    regime: str
    action: str
    required_n: int

    def summary(self) -> str:
        return (
            f"n={self.n}  rho_S={self.rho_S:.3f} (p={self.p_value:.4f})  "
            f"r={self.r:.3f}  rho_ST={self.rho_ST:+.2f}\n"
            f"regime: {self.regime} -> {self.action}"
        )


class Diagnostic:
    """Measure rank fidelity between a certificate and the truth over a family.

    certificate: callable f -> C(f) (the bound)
    truth:       callable f -> T(f) (the ground truth)
    """

    def __init__(self, certificate: Callable, truth: Callable,
                 bootstrap: int = 1000, permutations: int = 10000, seed: int = 0):
        self.certificate = certificate
        self.truth = truth
        self.bootstrap = bootstrap
        self.permutations = permutations
        self.seed = seed

    def run(self, designs) -> DiagnosticResult:
        designs = list(designs)
        C = np.array([float(self.certificate(f)) for f in designs])
        T = np.array([float(self.truth(f)) for f in designs])
        return self._from_arrays(C, T)

    def _from_arrays(self, C: np.ndarray, T: np.ndarray) -> DiagnosticResult:
        S = C - T
        rho, p = spearman(C, T)
        r = slack_ratio(S, T)
        rho_st = float(np.corrcoef(S, T)[0, 1]) if len(S) > 2 else 0.0
        ci = bootstrap_ci(C, T, self.bootstrap, seed=self.seed)
        p_perm = permutation_test(C, T, self.permutations, seed=self.seed)[0]
        r1 = theorem1_predict(S, T)
        r2 = theorem2_predict(S, T)

        regime, action = self._design_rule(rho)
        required_n = sample_size_required(rho_st)

        return DiagnosticResult(
            n=len(C), rho_S=float(rho), p_value=float(min(p, p_perm)), r=float(r),
            rho_ST=rho_st, cert_ci=ci, theorem1_rho=float(r1), theorem2_rho=float(r2),
            regime=regime, action=action, required_n=required_n,
        )

    @staticmethod
    def _design_rule(rho_S: float):
        """The Design Rule: descend only when rho_S > 0.9."""
        if rho_S > 0.9:
            return "safe", "descend against the certificate"
        if rho_S > 0.5:
            return "transition", "restrict to <= 10 candidates"
        return "unsafe", "certificate is uninformative; use a different method"
