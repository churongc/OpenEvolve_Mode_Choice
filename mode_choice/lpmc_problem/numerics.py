"""Train-only rank reduction and checked, unregularized MNL optimization."""
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, qr, solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from evolve_harness.problem import InvalidCandidate

FIT_SECONDS = 300
GRAD_TOL = 1e-6
RANK_RTOL = 1e-10


def objective(theta, x, y):
    utility = x @ theta
    log_p = utility - logsumexp(utility, axis=1, keepdims=True)
    index = np.arange(len(y))
    p = np.exp(log_p)
    mean = np.einsum("na,nak->nk", p, x)
    gradient = (mean - x[index, y]).mean(axis=0)
    return float(-log_p[index, y].mean()), gradient


def hessian(theta, x):
    utility = x @ theta
    p = np.exp(utility - logsumexp(utility, axis=1, keepdims=True))
    mean = np.einsum("na,nak->nk", p, x)
    flat = x.reshape(-1, x.shape[2])
    h = (flat.T @ (p.reshape(-1, 1) * flat) - mean.T @ mean) / len(x)
    return (h + h.T) / 2


def stability_check(theta, x, y, deadline):
    """Bounded continuation diagnostic, not a proof that a finite MLE exists."""
    initial = theta.copy()
    initial_loss, _ = objective(initial, x, y)
    initial_p = softmax(x @ initial, axis=1)
    steps = 0
    stop = "tight_gradient"
    for _ in range(8):
        if time.monotonic() >= deadline:
            stop = "time_budget"
            break
        loss, grad = objective(theta, x, y)
        if np.max(np.abs(grad)) <= 1e-10:
            break
        h = hessian(theta, x)
        direction = None
        for damping in (0.0, 1e-12, 1e-10, 1e-8):
            try:
                candidate = cho_solve(cho_factor(h + damping * np.eye(len(theta)),
                                                 lower=True, check_finite=False), grad,
                                      check_finite=False)
                if np.isfinite(candidate).all() and grad @ candidate > 0:
                    direction = candidate
                    break
            except np.linalg.LinAlgError:
                continue
        if direction is None:
            stop = "direction_failure"
            break
        accepted = False
        for j in range(30):
            if time.monotonic() >= deadline:
                stop = "time_budget"
                break
            trial = theta - (0.5**j)*direction
            new_loss, _ = objective(trial, x, y)
            if np.isfinite(new_loss) and new_loss <= loss - 1e-4*(0.5**j)*float(grad @ direction):
                theta = trial
                steps += 1
                accepted = True
                break
        if not accepted:
            if stop != "time_budget":
                stop = "line_search_stalled"
            break
    else:
        stop = "refinement_limit"
    loss, grad = objective(theta, x, y)
    # Keep the last iterate satisfying the primary numerical criterion.
    if not np.isfinite(loss) or np.max(np.abs(grad)) > GRAD_TOL:
        theta = initial
        loss, grad = objective(theta, x, y)
        stop = "refinement_discarded"
    final_p = softmax(x @ theta, axis=1)
    eigenvalues = np.linalg.eigvalsh(hessian(theta, x))
    minimum = float(eigenvalues[0])
    maximum = float(eigenvalues[-1])
    relative_change = float(np.linalg.norm(theta-initial) / max(np.linalg.norm(initial), 1e-12))
    probability_change = float(np.max(np.abs(final_p-initial_p)))
    warnings = []
    if minimum < 1e-8 or minimum/max(maximum, 1e-30) < 1e-10:
        warnings.append("weak_likelihood_curvature")
    if relative_change > .05:
        warnings.append("parameter_sensitive_to_additional_optimization")
    chosen = final_p[np.arange(len(y)), y]
    if np.min(chosen) > 1-1e-5:
        warnings.append("near_perfect_fit_possible_separation")
    if relative_change > .05 and probability_change < 1e-4 and initial_loss-loss < 1e-5:
        warnings.append("coefficient_drift_with_nearly_unchanged_predictions")
    if stop in ("time_budget", "direction_failure", "refinement_discarded", "refinement_limit", "line_search_stalled"):
        warnings.append("stability_check_incomplete")
    diagnostics = {"status": "warning" if warnings else "no_warning_detected",
                   "warnings": warnings, "refinement_steps": steps, "stop_reason": stop,
                   "coordinate_system": "training_QR_coordinates",
                   "parameter_relative_change": relative_change,
                   "max_training_probability_change": probability_change,
                   "training_nll_reduction": float(initial_loss-loss),
                   "min_hessian_eigenvalue": minimum, "max_hessian_eigenvalue": maximum,
                   "interpretation": "Heuristic stability diagnostics; finite-MLE existence not certified"}
    return theta, diagnostics


def fit_with_diagnostics(x, y):
    started = time.monotonic()
    deadline = started + FIT_SECONDS
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    if (x.ndim != 3 or x.shape[1] != 4 or len(x) != len(y)
            or not len(y) or not np.isfinite(x).all()
            or not np.isin(y, np.arange(4)).all()):
        raise ValueError("Invalid trusted fitter input")
    n, _, k = x.shape
    d = x - x[:, :1, :]
    # Common alternative-invariant columns have no effect on probabilities.
    scale = np.sqrt(np.mean(d * d, axis=(0, 1)))
    active = np.flatnonzero(scale > 0)
    info = {"solver_version": "qr_newton_lbfgs_v4", "declared_features": k,
            "zero_or_common_columns": np.flatnonzero(scale == 0).tolist(),
            "dependent_columns": [], "effective_rank": 0,
            "gradient_tolerance": GRAD_TOL, "attempts": []}

    def fail(reason):
        info["elapsed_seconds"] = time.monotonic() - started
        raise InvalidCandidate(reason, stage="fit", details={"fit": info})

    def remaining():
        if time.monotonic() > deadline:
            fail("MNL fit time budget exhausted; see saved fit diagnostics")

    if not len(active):
        info.update(converged=True, iterations=0, gradient_inf_norm=0.0,
                    train_mean_nll=float(np.log(4)), elapsed_seconds=time.monotonic()-started,
                    numerical_converged=True, fit_status="no_identifiable_parameters",
                    stability={"status": "not_applicable", "warnings": []})
        return np.zeros(k), info

    normalized = d[:, :, active] / scale[active]
    # Pivoted QR identifies dependent columns and preconditions the same utility space.
    q, r, piv = qr(normalized.reshape(-1, len(active)), mode="economic", pivoting=True,
                   check_finite=False)
    diagonal = np.abs(np.diag(r))
    rank = int(np.sum(diagonal > diagonal[0] * RANK_RTOL))
    retained = active[piv[:rank]]
    info["effective_rank"] = rank
    info["dependent_columns"] = active[piv[rank:]].tolist()
    z = q[:, :rank].reshape(n, 4, rank) * np.sqrt(n)
    del q, normalized, d
    remaining()
    theta = np.zeros(rank)
    total_iterations = 0

    def fun(t):
        remaining()
        value, grad = objective(t, z, y)
        if not np.isfinite(value) or not np.isfinite(grad).all():
            fail("MNL fit produced non-finite objective or gradient")
        return value, grad

    reason = "iteration_limit"
    for iteration in range(100):
        value, grad = fun(theta)
        if np.max(np.abs(grad)) <= GRAD_TOL:
            reason = "gradient_tolerance"
            break
        h = hessian(theta, z)
        direction = None
        for damping in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
            try:
                step = cho_solve(cho_factor(h + damping * np.eye(rank), lower=True,
                                           check_finite=False), grad, check_finite=False)
                if np.isfinite(step).all() and grad @ step > 0:
                    direction = step
                    break
            except np.linalg.LinAlgError:
                continue
        if direction is None:
            reason = "direction_failure"
            break
        decrease = float(grad @ direction)
        accepted = False
        for j in range(35):
            trial = theta - (0.5 ** j) * direction
            trial_value, _ = fun(trial)
            if trial_value <= value - 1e-4 * (0.5 ** j) * decrease:
                theta = trial
                total_iterations += 1
                accepted = True
                break
        if not accepted:
            reason = "line_search_stalled"
            break
    value, grad = fun(theta)
    info["attempts"].append({"method": "damped_newton", "stop_reason": reason,
                             "iterations": total_iterations,
                             "gradient_inf_norm": float(np.max(np.abs(grad)))})
    if np.max(np.abs(grad)) > GRAD_TOL:
        # One bounded numerical fallback, same likelihood and same train data.
        result = minimize(fun, theta, jac=True, method="L-BFGS-B",
                          options={"maxiter": 2000, "maxls": 50,
                                   "ftol": 1e-14, "gtol": GRAD_TOL / 2})
        theta = result.x
        total_iterations += int(result.nit)
        value, grad = fun(theta)
        info["attempts"].append({"method": "L-BFGS-B", "success": bool(result.success),
                                 "message": str(result.message), "iterations": int(result.nit),
                                 "gradient_inf_norm": float(np.max(np.abs(grad)))})
    info.update(iterations=total_iterations, train_mean_nll=value,
                gradient_inf_norm=float(np.max(np.abs(grad))),
                elapsed_seconds=time.monotonic()-started)
    if not np.isfinite(theta).all() or info["gradient_inf_norm"] > GRAD_TOL:
        fail("MNL fit failed gradient check after bounded solvers; see saved fit diagnostics")
    theta, stability = stability_check(theta, z, y, deadline)
    value, grad = objective(theta, z, y)
    info.update(stability=stability, numerical_converged=True,
                fit_status="warning" if stability["warnings"] else "numerically_converged_no_warning",
                train_mean_nll=value, gradient_inf_norm=float(np.max(np.abs(grad))),
                elapsed_seconds=time.monotonic()-started)
    # Transform back into the original named columns. Dropped columns receive zero.
    coefficients = np.zeros(k)
    coefficients[retained] = solve_triangular(r[:rank, :rank], theta * np.sqrt(n),
                                              check_finite=False) / scale[retained]
    if not np.isfinite(coefficients).all():
        fail("Non-finite coefficients after coordinate reconstruction")
    info["converged"] = True
    return coefficients, info


def fit(x, y):
    """Backward-compatible two-value interface for existing offline checks."""
    theta, info = fit_with_diagnostics(x, y)
    return theta, info["iterations"]
