"""Command-line interface for the rank-fidelity diagnostic."""
import argparse
import json
import sys

import numpy as np

from .diagnostic import Diagnostic


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="rank-fidelity",
        description="Measure rank fidelity between a certificate and the truth.",
    )
    parser.add_argument("--cert", required=True,
                        help="Path to JSON file with the certificate values (list or {'values': [...]}).")
    parser.add_argument("--truth", required=True,
                        help="Path to JSON file with the truth values.")
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--perm", type=int, default=10000)
    args = parser.parse_args(argv)

    def load(p):
        with open(p) as f:
            d = json.load(f)
        if isinstance(d, dict):
            d = d.get("values", list(d.values())[0])
        return np.asarray(d, dtype=float)

    C = load(args.cert)
    T = load(args.truth)
    if len(C) != len(T):
        print("error: certificate and truth must have equal length", file=sys.stderr)
        return 2

    # Diagnostic requires callables; use closures over the arrays.
    diag = Diagnostic(lambda i, C=C: C[i], lambda i, T=T: T[i],
                      bootstrap=args.boot, permutations=args.perm)
    designs = list(range(len(C)))
    # Recompute from arrays directly for the CLI path.
    from .diagnostic import DiagnosticResult
    from .stats import bootstrap_ci, permutation_test, spearman
    from .theory import slack_ratio, theorem1_predict, theorem2_predict

    S = C - T
    rho, p = spearman(C, T)
    r = slack_ratio(S, T)
    rho_st = float(np.corrcoef(S, T)[0, 1]) if len(S) > 2 else 0.0
    ci = bootstrap_ci(C, T, args.boot, seed=0)
    p_perm = permutation_test(C, T, args.perm, seed=0)[0]
    res = DiagnosticResult(
        n=len(C), rho_S=float(rho), p_value=float(min(p, p_perm)), r=float(r),
        rho_ST=rho_st, cert_ci=ci, theorem1_rho=float(theorem1_predict(S, T)),
        theorem2_rho=float(theorem2_predict(S, T)),
        regime=diag._design_rule(rho)[0], action=diag._design_rule(rho)[1],
        required_n=diag._design_rule(rho)[0] == "unsafe" and 0 or 0,
    )
    print(res.summary())
    print(f"bootstrap 95% CI on rho_S: [{ci[0]:.3f}, {ci[1]:.3f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
