"""Finite-difference check for the Study 1 IV propagation through its sieve fit.

Place this module beside iv_dr_factorial_mc_job.py. Run it directly, or call
check_study1_iv_propagation() from the packaged regression suite. The test
draws its own data and uses the production basis, ridge and box solver.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

# Also support loading this file by absolute path from the regression runner.
simulation_dir = str(Path(__file__).resolve().parent)
if simulation_dir not in sys.path:
    sys.path.insert(0, simulation_dir)
import iv_dr_factorial_mc_job as study1


def check_study1_iv_propagation():
    """Check the held-out and query-offset derivatives on every simulated site."""
    rng = np.random.default_rng(54641)
    n = 600
    x = rng.uniform(-1, 1, (n, 2))
    phi = study1.sieve2d(x)
    design = study1.bx(x)
    beta = rng.normal(size=4) * 0.3
    rho = 0.35
    anchor = rng.binomial(1, rho, n)
    h_anchor = rng.uniform(0.2, 0.7, n)
    ridge = 0.5
    fold = np.arange(n) % 2
    common_direction = rng.normal(size=4)
    directions_to_check = {
        "common_direction": np.stack((common_direction, common_direction)),
        "fold_specific_directions": rng.normal(size=(2, 4)),
    }
    errors = {}
    for name, directions in directions_to_check.items():
        def evaluate(t):
            # The held-out pseudo-outcome uses its fold-specific fitted beta.
            # The offset in the objective and the queried curve is the fold mean.
            fitted = beta + t * directions
            m = np.clip(expit(np.sum(design * fitted[fold], axis=1)), 1e-4, 1 - 1e-4)
            pseudo = m + (anchor / rho) * (h_anchor - m)
            offset = design @ fitted.mean(axis=0)
            coef, info = study1.solve_sieve_offset(phi, offset, pseudo, c_lam=ridge)
            assert info["opt_ok"] and info["interior_ok"], "Regular test fit required"
            return offset + phi @ coef

        eta = evaluate(0)
        psi = expit(eta)
        m = expit(design @ beta)
        assert np.all((m > 1e-4) & (m < 1 - 1e-4))
        w = psi * (1 - psi)
        q = (phi.T * w) @ phi / n + (ridge / n) * np.eye(phi.shape[1])
        c = (phi.T * w) @ design / n
        mean_direction = directions.mean(axis=0)
        heldout_change = m * (1 - m) * np.sum(design * directions[fold], axis=1)
        score_change = phi.T @ ((1 - anchor / rho) * heldout_change) / n
        query_change = design @ mean_direction
        offset_change = c @ mean_direction
        derivative = query_change + phi @ np.linalg.solve(q, score_change - offset_change)

        step = 1e-4
        difference = (evaluate(step) - evaluate(-step)) / (2 * step)
        errors[name] = float(np.max(np.abs(difference - derivative)))
        np.testing.assert_allclose(difference, derivative, atol=1e-7, rtol=1e-7)
        # Both contributions are resolvable by this experiment, even though the
        # unpenalised offset lies in the sieve span.
        pseudo_only = phi @ np.linalg.solve(q, score_change)
        assert np.max(np.abs(difference - pseudo_only)) > 1e-5
        assert np.max(np.abs(difference - (derivative - pseudo_only))) > 1e-5
    return errors


if __name__ == "__main__":
    print(check_study1_iv_propagation())
