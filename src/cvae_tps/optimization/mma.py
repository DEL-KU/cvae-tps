"""Method of Moving Asymptotes for small constrained problems."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, minimize

from .tps_optimization import RejectedDesign


FEASIBILITY_TOLERANCE = 1e-9
EVALUATION_LIMIT = "Forward thermal solve limit"


@dataclass
class MMAResult:
    x: np.ndarray
    success: bool
    message: str
    iterates: list
    trials: list
    nit: int = 0


def _subproblem(x, value, derivative, affine_count, simplex_count, low, high, bounds):
    """Solve the reciprocal model with exact affine rows and MMA slacks."""
    nonlinear_count = len(value) - affine_count
    n = len(x)
    # The simplex must hold even for intermediate material-property evaluations.
    relaxed = np.r_[np.arange(1, nonlinear_count),
                    np.arange(nonlinear_count + simplex_count, len(value))]
    slack_matrix = np.eye(len(value))[:, relaxed]
    slack_cost = 1000.
    d = derivative[:nonlinear_count]
    left, right = x - low, high - x
    regularization = 0.001 * np.abs(d) + 1e-7
    p = (np.maximum(d, 0.) + regularization) * right**2
    q = (np.maximum(-d, 0.) + regularization) * left**2

    def approximate(z):
        design = z[:n]
        change = design - x
        nonlinear = value[:nonlinear_count] + np.sum(change * (
            p / ((high - design) * right) - q / ((design - low) * left)
        ), axis=1)
        affine = value[nonlinear_count:] + derivative[nonlinear_count:] @ change
        return np.r_[nonlinear, affine] - slack_matrix @ z[n:]

    def jacobian(z):
        design = z[:n]
        design_jacobian = np.vstack((p / (high - design)**2 - q / (design - low)**2,
                                     derivative[nonlinear_count:]))
        return np.column_stack((design_jacobian, -slack_matrix))

    # Scaling the entire objective keeps the slack cost well scaled for SLSQP.
    def objective(z):
        slack = z[n:]
        return approximate(z)[0] / slack_cost + np.sum(slack + .5 * slack**2)

    def gradient(z):
        return np.r_[jacobian(z)[0, :n] / slack_cost, 1. + z[n:]]

    start = np.r_[x, np.maximum(value[relaxed], 0.)]
    settings = dict(jac=gradient, bounds=bounds + [(0., None)] * len(relaxed), method="SLSQP",
                    constraints={"type": "ineq", "fun": lambda z: -approximate(z)[1:],
                                 "jac": lambda z: -jacobian(z)[1:]})
    result = minimize(objective, start, **settings, options={"ftol": 1e-12, "maxiter": 150})
    # The scaled objective can satisfy SLSQP's stopping test before it takes a design step.
    if result.success and np.allclose(result.x[:n], x, rtol=0., atol=4 * np.spacing(np.maximum(1., np.abs(x)))):
        refined = minimize(objective, start, **settings, options={"ftol": 1e-14, "maxiter": 150})
        if refined.success:
            result = refined
    return result, approximate(result.x)


def _stationarity(x, evaluation, lower, upper, span, tolerance):
    """Largest linearized mass descent along the active, normalized constraints."""
    active = evaluation.values[1:] >= -tolerance
    constraints = evaluation.jacobian[1:][active] * span
    directions = list(zip(np.where(x - lower <= tolerance * span, 0., -1.),
                          np.where(upper - x <= tolerance * span, 0., 1.)))
    result = linprog(evaluation.jacobian[0] * span, A_ub=constraints,
                     b_ub=np.zeros(len(constraints)), bounds=directions, method="highs")
    return -result.fun if result.success else np.inf


def minimize_mma(evaluator, start, *, move_fraction=.25, max_iterations=45, step_tolerance=1e-4,
                 feasibility_tolerance=FEASIBILITY_TOLERANCE, evaluation_limit_reached=None):
    """Update the reciprocal models at each evaluable iterate.

    SLSQP solves the small convex subproblem. Backtracking is reserved for
    trials whose response or adjoint could not be evaluated.
    The optional limit check runs after evaluations, including rejected ones.
    Feasibility tolerances may be scalar or one per constraint.
    """
    tolerances = np.asarray(feasibility_tolerance, dtype=float)
    if (not 0 < move_fraction <= 1 or max_iterations < 1 or step_tolerance <= 0
            or tolerances.ndim > 1 or not np.isfinite(tolerances).all() or np.any(tolerances < 0.)):
        raise ValueError("Invalid MMA settings")
    space = evaluator.variables
    lower, upper = space.lower, space.upper
    span = upper - lower
    x = np.asarray(start, dtype=float)
    if (x.shape != lower.shape or not np.isfinite(x).all()
            or np.any(x < lower) or np.any(x > upper)):
        raise ValueError("The MMA start must lie within the variable bounds")
    evaluation = evaluator.evaluate(x, sensitivities=True)
    if tolerances.ndim and tolerances.shape != evaluation.values[1:].shape:
        raise ValueError("Supply one feasibility tolerance per constraint")
    iterates = [(x.copy(), evaluation.values.copy())]
    trials = []
    low, high = x - .5 * span, x + .5 * span
    previous = x
    previous_step = np.zeros_like(x)

    def converged():
        return (np.all(evaluation.values[1:] <= tolerances)
                and (not x.size or _stationarity(x, evaluation, lower, upper, span,
                                                 step_tolerance) <= step_tolerance))

    stationary = "First-order stationarity within tolerance"
    if not x.size:
        success = converged()
        return MMAResult(x, success, stationary if success else "Fixed design is infeasible", iterates, trials)
    for iteration in range(1, max_iterations + 1):
        if converged():
            return MMAResult(x, True, stationary, iterates, trials, iteration - 1)
        if evaluation_limit_reached is not None and evaluation_limit_reached():
            return MMAResult(x, False, EVALUATION_LIMIT, iterates, trials, iteration - 1)
        step = x - previous
        change = step * previous_step
        factor = np.where(change > 0, 1.2, np.where(change < 0, .7, 1.))
        low = x - np.clip(factor * (previous - low), .01 * span, 10. * span)
        high = x + np.clip(factor * (high - previous), .01 * span, 10. * span)
        for shrink in range(6):
            move = move_fraction * span * .5**shrink
            alpha = np.maximum.reduce([lower, x - move, low + .1 * (x - low)])
            beta = np.minimum.reduce([upper, x + move, high - .1 * (high - x)])
            approximation, predicted = _subproblem(
                x, evaluation.values, evaluation.jacobian, len(space.linear_names),
                space.simplex_count, low, high, list(zip(alpha, beta)),
            )
            if (approximation.success and np.isfinite(predicted).all()
                    and np.max(predicted[1:], initial=0.) <= 1e-8):
                break
        else:
            return MMAResult(x, False, f"MMA subproblem failed: {approximation.message}",
                             iterates, trials, iteration)

        direction = space.roundoff(approximation.x[:len(x)]) - x
        for backtrack in range(12):
            fraction = .5**backtrack
            candidate = space.roundoff(x + fraction * direction)
            if np.array_equal(candidate, x):
                return MMAResult(x, False, "MMA step reached numerical precision", iterates, trials, iteration)
            try:
                trial = evaluator.evaluate(candidate, sensitivities=True)
            except RejectedDesign as error:
                trials.append((iteration, fraction, candidate, None, str(error)))
                if evaluation_limit_reached is not None and evaluation_limit_reached():
                    return MMAResult(x, False, EVALUATION_LIMIT, iterates, trials, iteration)
                continue
            evaluation = trial
            trials.append((iteration, fraction, candidate, evaluation.values, "accepted"))
            previous_step, previous, x = step, x, candidate
            iterates.append((x.copy(), evaluation.values.copy()))
            break
        else:
            return MMAResult(x, False, "No evaluable MMA trial", iterates, trials, iteration)
    success = converged()
    message = stationary if success else "MMA iteration limit"
    if not success and evaluation_limit_reached is not None and evaluation_limit_reached():
        message = EVALUATION_LIMIT
    return MMAResult(x, success, message, iterates, trials, max_iterations)
